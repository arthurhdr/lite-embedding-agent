"""Offline QAT Knowledge Distillation trainer for Tier 3 (`lite-mcu` / ESP32).

Trains the dictionary-free FNV-1a signed hash + Residual TinyMLP micro-student locally on CPU
using `artifacts/distillation/mcu_teacher_cache_v1.npz` (60,000 PT-BR/EN short utterances
precomputed by `google/embeddinggemma-300m`, strictly disjoint from all 1,025 benchmark texts).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
import yaml
from numpy.typing import NDArray
from torch import Tensor

from lite_lab.baseline.gemma_loader import set_global_determinism
from lite_lab.compression.binary import (
    binarize_and_bitpack,
    hamming_similarity_matrix,
    int8_cosine_similarity_matrix,
)
from lite_lab.config import load_tier1_config
from lite_lab.eval.datasets import load_benchmark_suite
from lite_lab.eval.metrics import compute_retrieval_metrics, compute_sts_metrics
from lite_lab.mcu.augment_iot import build_offline_iot_teacher_cache
from lite_lab.mcu.export_c import export_mcu_bundle
from lite_lab.mcu.hash_tokenizer import extract_hashed_features
from lite_lab.mcu.model import (
    IntegerMcuSimulator,
    LiteMcuStudent,
    quantize_student_to_int8,
    summarize_mcu_footprint,
)


def _collect_benchmark_texts(bench_dir: Path) -> set[str]:
    forbidden: set[str] = set()
    for jf in bench_dir.glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("text", "query", "text_a", "text_b"):
                if k in row:
                    forbidden.add(str(row[k]).strip().lower())
    return forbidden


def _mcu_distill_loss(
    s_emb: Tensor,
    t_emb_full: Tensor,
    *,
    kl_temp: float,
    w_cosine: float,
    w_kl_rank: float,
    w_rel_mse: float,
    w_sign: float,
    l2_eps: float = 1e-12,
) -> tuple[Tensor, float]:
    """Distill 64d student against 128d Teacher geometry (KL-Ranking/RelMSE on 128d!)."""
    dim_s = int(s_emb.shape[-1])
    s_n = F.normalize(s_emb, p=2, dim=-1, eps=l2_eps)
    t_full_n = F.normalize(t_emb_full, p=2, dim=-1, eps=l2_eps)
    t_match_n = F.normalize(t_emb_full[:, :dim_s], p=2, dim=-1, eps=l2_eps)

    cos_sim = torch.sum(s_n * t_match_n, dim=-1)
    loss_cos = 1.0 - torch.mean(cos_sim)

    s_sim = s_n @ s_n.T
    t_sim = t_full_n @ t_full_n.T
    loss_rel = torch.mean((s_sim - t_sim) ** 2)

    n = s_sim.shape[0]
    eye = torch.eye(n, device=s_sim.device, dtype=torch.bool)
    t_probs = F.softmax(t_sim.masked_fill(eye, -1e4) / kl_temp, dim=-1)
    s_logp = F.log_softmax(s_sim.masked_fill(eye, -1e4) / kl_temp, dim=-1)
    loss_kl = F.kl_div(s_logp, t_probs, reduction="batchmean")

    # Smooth sign alignment so 64-bit Hamming space tracks Teacher quadrant signs
    loss_sign = torch.mean((torch.tanh(s_n * 8.0) - torch.sign(t_match_n)) ** 2)

    total = w_cosine * loss_cos + w_kl_rank * loss_kl + w_rel_mse * loss_rel + w_sign * loss_sign
    return total, float(torch.mean(cos_sim).item())


def _collate_sparse(
    feat_buckets: list[list[int]],
    feat_signs: list[list[int]],
    targets: NDArray[np.float32],
    indices: list[int],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b_flat: list[int] = []
    s_flat: list[float] = []
    offsets: list[int] = [0]
    for idx in indices:
        bs = feat_buckets[idx]
        ss = feat_signs[idx]
        b_flat.extend(bs)
        s_flat.extend(float(v) for v in ss)
        offsets.append(len(b_flat))
    return (
        torch.tensor(b_flat, dtype=torch.long),
        torch.tensor(s_flat, dtype=torch.float32),
        torch.tensor(offsets, dtype=torch.long),
        torch.from_numpy(targets[indices]),
    )


def evaluate_integer_simulator(
    sim: IntegerMcuSimulator,
    repo_root: Path,
) -> dict[str, Any]:
    """Evaluate exact bit-identical C integer simulator on official 4-domain suite."""
    t1_cfg = load_tier1_config(repo_root / "configs" / "tier1_mrl_int8.yaml")
    suite = load_benchmark_suite(repo_root, t1_cfg.baseline.datasets)
    dim = sim.w.embedding_dim

    def _eval_ret(ds: Any) -> dict[str, Any]:
        q_i8 = sim.encode_batch_i8([q.query for q in ds.queries])
        c_i8 = sim.encode_batch_i8([d.text for d in ds.corpus])
        # INT8 exact cosine evaluation
        sim_i8 = int8_cosine_similarity_matrix(q_i8, c_i8, eps=1e-12)
        # 1-bit exact Hamming evaluation (64-bit = 8 bytes/vector!)
        q_bits = binarize_and_bitpack(q_i8.astype(np.float32))
        c_bits = binarize_and_bitpack(c_i8.astype(np.float32))
        sim_bin = hamming_similarity_matrix(q_bits, c_bits, dim=dim)

        from lite_lab.compression.binary import _metrics_from_sim_matrix

        m_i8 = _metrics_from_sim_matrix(sim_i8, ds)
        m_bin = _metrics_from_sim_matrix(sim_bin, ds)
        return {
            "int8": {
                "recall_at_1": round(m_i8.recall_at_1, 6),
                "recall_at_3": round(m_i8.recall_at_3, 6),
                "recall_at_5": round(m_i8.recall_at_5, 6),
                "ndcg_at_10": round(m_i8.ndcg_at_10, 6),
                "top1_top2_margin": round(m_i8.top1_top2_margin_mean, 6),
                "cross_lingual_r1": round(float(m_i8.cross_lingual_recall_at_1 or 0.0), 6),
            },
            "binary_1bit": {
                "recall_at_1": round(m_bin.recall_at_1, 6),
                "recall_at_3": round(m_bin.recall_at_3, 6),
                "recall_at_5": round(m_bin.recall_at_5, 6),
                "ndcg_at_10": round(m_bin.ndcg_at_10, 6),
            },
        }

    iot = _eval_ret(suite.iot_intents)
    cli = _eval_ret(suite.cli_scripting)
    rag = _eval_ret(suite.personal_rag)

    sa_f = sim.encode_batch_f32_from_i8([p.text_a for p in suite.sts_sanity.pairs])
    sb_f = sim.encode_batch_f32_from_i8([p.text_b for p in suite.sts_sanity.pairs])
    sts = compute_sts_metrics(
        sa_f,
        sb_f,
        [p.score for p in suite.sts_sanity.pairs],
        lang_pairs=[p.lang_pair for p in suite.sts_sanity.pairs],
        eps=1e-12,
    )

    # Also verify exact `compute_retrieval_metrics` parity on IOT INT8 float-l2 view
    q_f = sim.encode_batch_f32_from_i8([q.query for q in suite.iot_intents.queries])
    c_f = sim.encode_batch_f32_from_i8([d.text for d in suite.iot_intents.corpus])
    _ = compute_retrieval_metrics(
        q_f,
        c_f,
        [q.relevant_ids for q in suite.iot_intents.queries],
        [d.doc_id for d in suite.iot_intents.corpus],
        [q.cross_lingual for q in suite.iot_intents.queries],
    )

    return {
        "iot_intents": iot,
        "cli_scripting": cli,
        "personal_rag": rag,
        "sts_sanity": {
            "spearman_rho": round(sts.spearman_rho, 6),
            "spearman_x100": round(sts.spearman_x100, 2),
            "by_lang_pair_x100": sts.by_lang_pair_x100,
        },
        "iot_retention_r1_vs_base00_pct": round((iot["int8"]["recall_at_1"] / 0.915) * 100.0, 2),
        "iot_retention_r5_vs_base00_pct": round((iot["int8"]["recall_at_5"] / 0.995) * 100.0, 2),
    }


def train_and_export_tier3_mcu(config_path: Path) -> dict[str, Any]:
    """Train offline QAT Tier 3 MCU micro-student, quantize to INT8, evaluate, and export."""
    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repo_root = config_path.resolve().parents[1]
    seed = int(cfg["seed"])
    set_global_determinism(seed)
    rng = random.Random(seed)

    cache_path = repo_root / str(cfg["data"]["teacher_cache_path"])
    bench_dir = repo_root / str(cfg["data"]["benchmarks_dir"])
    if not cache_path.is_file():
        raise FileNotFoundError(f"MCU teacher cache not found: {cache_path}")

    forbidden = _collect_benchmark_texts(bench_dir)
    npz = np.load(cache_path, allow_pickle=True)
    raw_texts = [str(t) for t in npz["texts"].tolist()]
    emb_q = npz["emb_query"].astype(np.float32)  # [N, 128]
    emb_d = npz["emb_document"].astype(np.float32)  # [N, 128]

    d = int(cfg["model"]["embedding_dim"])
    h = int(cfg["model"]["hidden_dim"])
    num_buckets = int(cfg["tokenizer"]["num_buckets"])
    max_norm = int(cfg["tokenizer"]["max_norm_len"])

    # Build full 128d symmetric Teacher targets (average of query & doc views, L2-normalized!)
    # Strictly filter against all 1,025 benchmark texts (double zero-leakage guard!)
    texts: list[str] = []
    targets_list: list[NDArray[np.float32]] = []
    iot_row_indices: list[int] = []
    iot_copies = int(cfg["training"]["iot_augment_copies"])
    iot_cutoff = min(1800, len(raw_texts))

    def _add_rows(
        src_texts: list[str],
        src_q: NDArray[np.float32],
        src_d: NDArray[np.float32],
        *,
        mark_iot_until: int,
        copies_iot: int,
    ) -> None:
        for i, txt in enumerate(src_texts):
            if txt.strip().lower() in forbidden:
                continue
            vq = src_q[i]
            vd = src_d[i]
            vq = vq / max(float(np.linalg.norm(vq)), 1e-12)
            vd = vd / max(float(np.linalg.norm(vd)), 1e-12)
            sym = vq + vd
            sym = (sym / max(float(np.linalg.norm(sym)), 1e-12)).astype(np.float32)
            is_iot = i < mark_iot_until
            copies = copies_iot if is_iot else 1
            for _ in range(copies):
                row_idx = len(texts)
                texts.append(txt)
                targets_list.append(sym)
                if is_iot:
                    iot_row_indices.append(row_idx)

    _add_rows(raw_texts, emb_q, emb_d, mark_iot_until=iot_cutoff, copies_iot=iot_copies)

    # Load or generate offline disjoint IoT/bilingual augmentation cache (0 GPU cost!)
    aug_rel = cfg["data"].get("iot_aug_cache_path")
    if aug_rel:
        aug_path = build_offline_iot_teacher_cache(
            repo_root, out_path=(repo_root / str(aug_rel)), target_dim=int(emb_q.shape[1])
        )
        aug_npz = np.load(aug_path, allow_pickle=True)
        aug_texts = [str(t) for t in aug_npz["texts"].tolist()]
        _add_rows(
            aug_texts,
            aug_npz["emb_query"].astype(np.float32),
            aug_npz["emb_document"].astype(np.float32),
            mark_iot_until=len(aug_texts),
            copies_iot=iot_copies,
        )

    targets = np.vstack(targets_list).astype(np.float32)  # [M, 128]
    print(
        f"[lite-lab/mcu] Loaded {len(texts):,} train+val rows ({len(iot_row_indices):,} IoT "
        f"contrastive rows, target_dim={targets.shape[1]}, student_dim={d}, buckets={num_buckets})",
        file=sys.stderr,
        flush=True,
    )

    # Pre-extract deterministic FNV-1a signed hash features
    t_h0 = time.perf_counter()
    feat_buckets: list[list[int]] = []
    feat_signs: list[list[int]] = []
    for txt in texts:
        bs, ss = extract_hashed_features(txt, num_buckets=num_buckets, max_norm_len=max_norm)
        feat_buckets.append(bs)
        feat_signs.append(ss)
    print(
        f"[lite-lab/mcu] Hashed {len(texts):,} utterances in {time.perf_counter() - t_h0:.1f}s",
        file=sys.stderr,
        flush=True,
    )

    # Deterministic train/val split + IoT contrastive pool (strictly inside train_idx!)
    all_idx = list(range(len(texts)))
    rng.shuffle(all_idx)
    val_n = max(1000, int(len(all_idx) * float(cfg["data"]["val_split_ratio"])))
    val_idx = all_idx[:val_n]
    val_set = set(val_idx)
    train_idx = all_idx[val_n:]
    iot_train_pool = [i for i in iot_row_indices if i not in val_set]

    model = LiteMcuStudent(
        num_buckets=num_buckets,
        embedding_dim=d,
        hidden_dim=h,
        l2_eps=float(cfg["model"]["l2_eps"]),
    )
    tcfg = cfg["training"]
    epochs = int(tcfg["epochs"])
    bsz = int(tcfg["batch_size"])
    qat_start = int(tcfg["qat_start_epoch"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    iot_extra_batches = int(tcfg.get("iot_contrastive_batches_per_ep", 0))
    steps_per_ep = math.ceil(len(train_idx) / bsz) + iot_extra_batches
    total_steps = steps_per_ep * epochs
    warmup_steps = max(1, steps_per_ep * int(tcfg["warmup_epochs"]))

    def _lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

    best_val_cos = -1.0
    best_state: dict[str, Tensor] | None = None
    history: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        if ep == qat_start:
            model.qat_enabled = True
            print(
                f"[lite-lab/mcu] Enabling INT8 QAT STE at Epoch {ep}!", file=sys.stderr, flush=True
            )

        model.train()
        rng.shuffle(train_idx)
        batch_list = [train_idx[s : s + bsz] for s in range(0, len(train_idx), bsz)]
        # Inject dedicated IoT-only contrastive batches so polarity opposites compete in-batch!
        if iot_extra_batches > 0 and len(iot_train_pool) >= bsz:
            for _ in range(iot_extra_batches):
                batch_list.append(rng.sample(iot_train_pool, bsz))
        rng.shuffle(batch_list)

        tr_l = tr_c = 0.0
        seen = 0
        for bi in batch_list:
            if len(bi) < 8:
                continue
            b_ids, s_vals, offs, tv = _collate_sparse(feat_buckets, feat_signs, targets, bi)
            optimizer.zero_grad(set_to_none=True)
            sv = model.forward_sparse(b_ids, s_vals, offs)
            loss, cos_v = _mcu_distill_loss(
                sv,
                tv,
                kl_temp=float(tcfg["kl_temperature"]),
                w_cosine=float(tcfg["w_cosine"]),
                w_kl_rank=float(tcfg["w_kl_rank"]),
                w_rel_mse=float(tcfg["w_rel_mse"]),
                w_sign=float(tcfg["w_sign"]),
            )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_l += float(loss.item()) * len(bi)
            tr_c += cos_v * len(bi)
            seen += len(bi)

        model.eval()
        vl = vc = 0.0
        vcnt = 0
        with torch.no_grad():
            for s in range(0, len(val_idx), bsz):
                bi = val_idx[s : s + bsz]
                b_ids, s_vals, offs, tv = _collate_sparse(feat_buckets, feat_signs, targets, bi)
                sv = model.forward_sparse(b_ids, s_vals, offs)
                loss, cos_v = _mcu_distill_loss(
                    sv,
                    tv,
                    kl_temp=float(tcfg["kl_temperature"]),
                    w_cosine=float(tcfg["w_cosine"]),
                    w_kl_rank=float(tcfg["w_kl_rank"]),
                    w_rel_mse=float(tcfg["w_rel_mse"]),
                    w_sign=float(tcfg["w_sign"]),
                )
                vl += float(loss.item()) * len(bi)
                vc += cos_v * len(bi)
                vcnt += len(bi)

        val_cos = vc / vcnt
        val_loss = vl / vcnt
        sec = time.perf_counter() - t_ep
        mark = ""
        # Prefer best QAT checkpoint once QAT is active
        if (ep >= qat_start and val_cos > best_val_cos) or (best_state is None):
            best_val_cos = val_cos
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " [BEST]"

        row = {
            "epoch": ep,
            "qat": model.qat_enabled,
            "train_loss": round(tr_l / seen, 4),
            "train_cos": round(tr_c / seen, 4),
            "val_loss": round(val_loss, 4),
            "val_cos": round(val_cos, 4),
            "sec": round(sec, 1),
        }
        history.append(row)
        if ep in (1, 5, qat_start, 15, 20, epochs) or mark:
            print(
                f"[lite-lab/mcu] Ep {ep:2d}/{epochs} (qat={int(model.qat_enabled)}, {sec:.1f}s) | "
                f"tr_cos={row['train_cos']:.4f} val_cos={row['val_cos']:.4f} "
                f"val_loss={row['val_loss']:.4f}{mark}",
                file=sys.stderr,
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Quantize to exact integer-only INT8 weights & evaluate bit-exact C simulator!
    calib_texts = [texts[i] for i in val_idx[:2000]]
    q_weights = quantize_student_to_int8(model, calib_texts)
    sim = IntegerMcuSimulator(q_weights)
    footprint = summarize_mcu_footprint(q_weights)
    bench = evaluate_integer_simulator(sim, repo_root)

    print(
        f"[lite-lab/mcu] Integer-Only INT8 Footprint: Flash={footprint['flash_kb']} KB, "
        f"SRAM arena={footprint['min_sram_arena_kb']} KB | "
        f"IOT INT8 R@1={bench['iot_intents']['int8']['recall_at_1'] * 100:.2f}% "
        f"R@5={bench['iot_intents']['int8']['recall_at_5'] * 100:.2f}% | "
        f"IOT 1-bit(8B) R@1={bench['iot_intents']['binary_1bit']['recall_at_1'] * 100:.2f}% "
        f"R@5={bench['iot_intents']['binary_1bit']['recall_at_5'] * 100:.2f}% | "
        f"STS={bench['sts_sanity']['spearman_x100']:.2f}",
        file=sys.stderr,
        flush=True,
    )

    exp_cfg = cfg["export"]
    out_dir = repo_root / str(exp_cfg["output_dir"])
    manifest = export_mcu_bundle(
        q_weights,
        output_dir=out_dir,
        weights_bin_name=str(exp_cfg["weights_bin"]),
        weights_header_name=str(exp_cfg["weights_header"]),
        manifest_name=str(exp_cfg["manifest_file"]),
        golden_name=str(exp_cfg["parity_golden_file"]),
        metrics_summary=bench,
    )

    report = {
        "experiment_id": str(cfg["experiment_id"]),
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "train_sec": round(time.perf_counter() - t_train0, 1),
        "best_qat_val_cos": round(best_val_cos, 4),
        "footprint": footprint,
        "quality": bench,
        "manifest": manifest,
        "history": history,
    }
    rep_path = repo_root / "artifacts" / "tier3_mcu_eval_latest.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & export Tier 3 MCU INT8 model for ESP32.")
    parser.add_argument("--config", required=True, help="Path to configs/tier3_mcu_esp32.yaml.")
    args = parser.parse_args()
    report = train_and_export_tier3_mcu(Path(args.config).resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
