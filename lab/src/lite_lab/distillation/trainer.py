"""Deterministic CPU Knowledge Distillation trainer and evaluator for Tier 2 (lite-edge)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from tokenizers import Tokenizer

from lite_lab.baseline.gemma_loader import l2_normalize_vectors, set_global_determinism
from lite_lab.compression.mrl import truncate_and_normalize
from lite_lab.config import Tier2Config, load_tier2_config
from lite_lab.distillation.losses import compute_distillation_loss
from lite_lab.distillation.student import (
    LiteEdgeStudent,
    initialize_student_from_teacher,
    load_student_checkpoint,
    save_student_checkpoint,
)
from lite_lab.eval.datasets import RetrievalDataset, load_benchmark_suite
from lite_lab.eval.metrics import RetrievalMetrics, compute_retrieval_metrics, compute_sts_metrics


def _load_pruned_tokenizer_and_prompts(
    tok_dir: Path, max_seq_length: int
) -> tuple[Any, dict[str, str], int]:
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    pad_token = "<pad>"
    tok_cfg_path = tok_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if isinstance(tok_cfg.get("pad_token"), str):
            pad_token = str(tok_cfg["pad_token"])
    pad_id = int(tok.token_to_id(pad_token) or 0)
    tok.enable_truncation(max_length=max_seq_length)
    tok.enable_padding(pad_id=pad_id, pad_token=pad_token)

    prompts_path = tok_dir / "config_sentence_transformers.json"
    prompts: dict[str, str] = {}
    if prompts_path.is_file():
        st_cfg = json.loads(prompts_path.read_text(encoding="utf-8"))
        prompts = dict(st_cfg.get("prompts", {}) or {})
    return tok, prompts, pad_id


def _apply_prompt(text: str, prompt_name: str, prompts: dict[str, str]) -> str:
    prefix = prompts.get(prompt_name, "")
    return f"{prefix}{text}" if prefix else text


def _make_length_bucketed_batches(
    indices: list[int],
    lengths: list[int],
    batch_size: int,
    rng: random.Random,
    *,
    shuffle: bool,
) -> list[list[int]]:
    """Group similar-length sequences to minimize CPU padding waste (3-5x faster training)."""
    work = list(indices)
    if shuffle:
        # Sort by length with light jitter so batches stay compact yet diverse across epochs
        work.sort(key=lambda idx: lengths[idx] + rng.randint(-4, 4))
    else:
        work.sort(key=lambda idx: lengths[idx])
    batches = [work[i : i + batch_size] for i in range(0, len(work), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def _collate_ids(
    batch_indices: list[int],
    encoded_ids: list[list[int]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(encoded_ids[i]) for i in batch_indices)
    bs = len(batch_indices)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    for row, idx in enumerate(batch_indices):
        seq = encoded_ids[idx]
        seq_len = len(seq)
        input_ids[row, :seq_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, :seq_len] = 1
    return input_ids, attention_mask


@torch.no_grad()
def encode_with_student(
    student: LiteEdgeStudent,
    tokenizer: Any,
    prompts: dict[str, str],
    texts: list[str],
    *,
    prompt_name: str,
    batch_size: int = 32,
    target_dim: int | None = None,
    l2_eps: float = 1e-12,
) -> NDArray[np.float32]:
    """Encode texts using PyTorch `LiteEdgeStudent` matching ONNX/Rust behavior."""
    student.eval()
    prefixed = [_apply_prompt(t, prompt_name, prompts) for t in texts]
    chunks: list[NDArray[np.float32]] = []
    for start in range(0, len(prefixed), batch_size):
        batch = prefixed[start : start + batch_size]
        encs = tokenizer.encode_batch(batch)
        ids = torch.tensor([e.ids for e in encs], dtype=torch.long)
        mask = torch.tensor([e.attention_mask for e in encs], dtype=torch.long)
        out = student(ids, mask).cpu().numpy().astype(np.float32)  # [B, D]
        if target_dim is not None and target_dim < out.shape[1]:
            out = truncate_and_normalize(out, target_dim, eps=l2_eps)
        else:
            out = l2_normalize_vectors(out, eps=l2_eps)
        chunks.append(out)
    return np.vstack(chunks).astype(np.float32)


def _eval_student_retrieval(
    student: LiteEdgeStudent,
    tokenizer: Any,
    prompts: dict[str, str],
    dataset: RetrievalDataset,
    *,
    query_prompt: str,
    doc_prompt: str,
    target_dim: int | None,
    l2_eps: float,
) -> RetrievalMetrics:
    q_emb = encode_with_student(
        student,
        tokenizer,
        prompts,
        [q.query for q in dataset.queries],
        prompt_name=query_prompt,
        target_dim=target_dim,
        l2_eps=l2_eps,
    )
    c_emb = encode_with_student(
        student,
        tokenizer,
        prompts,
        [d.text for d in dataset.corpus],
        prompt_name=doc_prompt,
        target_dim=target_dim,
        l2_eps=l2_eps,
    )
    return compute_retrieval_metrics(
        query_embeddings=q_emb,
        corpus_embeddings=c_emb,
        relevant_id_lists=[q.relevant_ids for q in dataset.queries],
        corpus_ids=[d.doc_id for d in dataset.corpus],
        cross_lingual_flags=[q.cross_lingual for q in dataset.queries],
        eps=l2_eps,
    )


def evaluate_student_on_benchmarks(
    cfg: Tier2Config,
    student: LiteEdgeStudent,
    tokenizer: Any,
    prompts: dict[str, str],
) -> dict[str, Any]:
    """Evaluate `LiteEdgeStudent` on all 4 benchmark domains at `128d` and `64d` vs BASE-00."""
    base = cfg.baseline
    suite = load_benchmark_suite(cfg.repo_root, base.datasets)

    # Reference BASE-00 numbers for exact retention %
    base_latest = (
        cfg.repo_root / base.output.artifacts_dir / f"{base.output.report_prefix}_latest.json"
    )
    base_rep = json.loads(base_latest.read_text(encoding="utf-8"))
    bq = base_rep["quality"]
    base_iot_r1 = float(bq["iot_intents"]["recall_at_1"])
    base_cli_ndcg = float(bq["cli_scripting"]["ndcg_at_10"])
    base_rag_ndcg = float(bq["personal_rag"]["ndcg_at_10"])
    base_sts_rho = float(bq["sts_sanity"]["spearman_rho"])
    base_comp = float(bq["composite_score"])

    eval_by_dim: dict[str, Any] = {}
    for dim in sorted(cfg.student.mrl_dims, reverse=True):
        iot_m = _eval_student_retrieval(
            student,
            tokenizer,
            prompts,
            suite.iot_intents,
            query_prompt=base.model.prompts.query,
            doc_prompt=base.model.prompts.document,
            target_dim=dim,
            l2_eps=cfg.student.l2_eps,
        )
        cli_m = _eval_student_retrieval(
            student,
            tokenizer,
            prompts,
            suite.cli_scripting,
            query_prompt=base.model.prompts.query,
            doc_prompt=base.model.prompts.document,
            target_dim=dim,
            l2_eps=cfg.student.l2_eps,
        )
        rag_m = _eval_student_retrieval(
            student,
            tokenizer,
            prompts,
            suite.personal_rag,
            query_prompt=base.model.prompts.query,
            doc_prompt=base.model.prompts.document,
            target_dim=dim,
            l2_eps=cfg.student.l2_eps,
        )
        emb_a = encode_with_student(
            student,
            tokenizer,
            prompts,
            [p.text_a for p in suite.sts_sanity.pairs],
            prompt_name=base.model.prompts.sts,
            target_dim=dim,
            l2_eps=cfg.student.l2_eps,
        )
        emb_b = encode_with_student(
            student,
            tokenizer,
            prompts,
            [p.text_b for p in suite.sts_sanity.pairs],
            prompt_name=base.model.prompts.sts,
            target_dim=dim,
            l2_eps=cfg.student.l2_eps,
        )
        sts_m = compute_sts_metrics(
            emb_a,
            emb_b,
            [p.score for p in suite.sts_sanity.pairs],
            lang_pairs=[p.lang_pair for p in suite.sts_sanity.pairs],
            eps=cfg.student.l2_eps,
        )

        comp = (iot_m.recall_at_1 + cli_m.ndcg_at_10 + rag_m.ndcg_at_10 + sts_m.spearman_rho) / 4.0
        eval_by_dim[f"{dim}d"] = {
            "dim": dim,
            "iot_intents": dataclasses.asdict(iot_m),
            "cli_scripting": dataclasses.asdict(cli_m),
            "personal_rag": dataclasses.asdict(rag_m),
            "sts_sanity": dataclasses.asdict(sts_m),
            "composite_score": round(comp, 6),
            "retention_vs_base00_pct": {
                "iot_r1": round((iot_m.recall_at_1 / base_iot_r1) * 100.0, 2),
                "iot_r5": round(iot_m.recall_at_5 * 100.0, 2),
                "cli_ndcg10": round((cli_m.ndcg_at_10 / base_cli_ndcg) * 100.0, 2),
                "cli_r5": round(cli_m.recall_at_5 * 100.0, 2),
                "rag_ndcg10": round((rag_m.ndcg_at_10 / base_rag_ndcg) * 100.0, 2),
                "rag_r5": round(rag_m.recall_at_5 * 100.0, 2),
                "sts_spearman": round((sts_m.spearman_rho / base_sts_rho) * 100.0, 2),
                "composite": round((comp / base_comp) * 100.0, 2),
            },
        }
    return eval_by_dim


def train_tier2_student(cfg: Tier2Config) -> dict[str, Any]:
    """Run full CPU Knowledge Distillation training and evaluate best validation checkpoint."""
    tr = cfg.training
    set_global_determinism(tr.seed)
    threads = tr.num_threads if tr.num_threads > 0 else (os.cpu_count() or 1)
    torch.set_num_threads(threads)

    tok_dir = cfg.repo_root / cfg.tokenizer_pruning.output_dir
    tokenizer, prompts, pad_id = _load_pruned_tokenizer_and_prompts(
        tok_dir, cfg.student.max_seq_length
    )

    # Load precomputed distillation corpus + Teacher embeddings
    corpus_path = cfg.repo_root / cfg.distillation_corpus.corpus_file
    cache_path = cfg.repo_root / cfg.distillation_corpus.teacher_cache_file
    rows = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    npz = np.load(cache_path)
    teacher_emb = torch.from_numpy(npz["embeddings"].astype(np.float32))  # [N, 256]
    is_val: NDArray[np.bool_] = npz["is_val"]

    print(
        f"[lite-lab/distill] Tokenizing {len(rows)} samples with pruned 16k BPE tokenizer...",
        file=sys.stderr,
        flush=True,
    )
    # Disable batch padding during pre-tokenization so we store exact unpadded lengths for bucketing
    tokenizer.no_padding()
    encoded_ids: list[list[int]] = []
    lengths: list[int] = []
    for row in rows:
        text = _apply_prompt(str(row["text"]), str(row["prompt_name"]), prompts)
        ids = list(tokenizer.encode(text).ids)
        encoded_ids.append(ids)
        lengths.append(len(ids))
    # Re-enable padding for evaluation calls
    tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

    train_indices = [i for i in range(len(rows)) if not bool(is_val[i])]
    val_indices = [i for i in range(len(rows)) if bool(is_val[i])]

    student, arch_info = initialize_student_from_teacher(cfg)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=tr.learning_rate,
        weight_decay=tr.weight_decay,
    )

    rng = random.Random(tr.seed)
    steps_per_epoch = math.ceil(len(train_indices) / tr.batch_size)
    total_steps = steps_per_epoch * tr.epochs
    warmup_steps = max(1, int(total_steps * tr.warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    @torch.no_grad()
    def _eval_val() -> dict[str, float]:
        student.eval()
        val_batches = _make_length_bucketed_batches(
            val_indices, lengths, tr.batch_size, rng, shuffle=False
        )
        tot_loss = 0.0
        tot_cos = 0.0
        tot_rel = 0.0
        count = 0
        for b_idxs in val_batches:
            b_ids, b_mask = _collate_ids(b_idxs, encoded_ids, pad_id)
            t_vec = teacher_emb[b_idxs]
            s_vec = student(b_ids, b_mask)
            lb = compute_distillation_loss(
                s_vec,
                t_vec,
                cosine_weight=tr.cosine_loss_weight,
                relational_weight=tr.relational_loss_weight,
                mrl_64_weight=tr.mrl_64_loss_weight,
                l2_eps=cfg.student.l2_eps,
            )
            bs = len(b_idxs)
            tot_loss += float(lb.total.item()) * bs
            tot_cos += float(1.0 - lb.cosine_128.item()) * bs
            tot_rel += float(lb.relational_128.item()) * bs
            count += bs
        return {
            "val_loss": round(tot_loss / count, 6),
            "val_cosine_128": round(tot_cos / count, 5),
            "val_rel_mse": round(tot_rel / count, 6),
        }

    ckpt_dir = cfg.repo_root / tr.checkpoint_dir
    best_ckpt = ckpt_dir / "best_student.pt"

    val0 = _eval_val()
    print(
        f"[lite-lab/distill] Epoch 0 (Teacher init, pre-train): "
        f"val_loss={val0['val_loss']:.5f} val_cos128={val0['val_cosine_128']:.4f} "
        f"val_rel_mse={val0['val_rel_mse']:.5f}",
        file=sys.stderr,
        flush=True,
    )

    history: list[dict[str, Any]] = [{"epoch": 0, **val0}]
    best_val_loss = val0["val_loss"]
    save_student_checkpoint(student, best_ckpt, {"epoch": 0, **val0, **arch_info})

    t_train_start = time.perf_counter()
    for epoch in range(1, tr.epochs + 1):
        t_ep = time.perf_counter()
        student.train()
        batches = _make_length_bucketed_batches(
            train_indices, lengths, tr.batch_size, rng, shuffle=True
        )
        ep_loss = 0.0
        ep_cos = 0.0
        seen = 0
        for b_idxs in batches:
            b_ids, b_mask = _collate_ids(b_idxs, encoded_ids, pad_id)
            t_vec = teacher_emb[b_idxs]

            optimizer.zero_grad(set_to_none=True)
            s_vec = student(b_ids, b_mask)
            lb = compute_distillation_loss(
                s_vec,
                t_vec,
                cosine_weight=tr.cosine_loss_weight,
                relational_weight=tr.relational_loss_weight,
                mrl_64_weight=tr.mrl_64_loss_weight,
                l2_eps=cfg.student.l2_eps,
            )
            lb.total.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            bs = len(b_idxs)
            ep_loss += float(lb.total.item()) * bs
            ep_cos += float(1.0 - lb.cosine_128.item()) * bs
            seen += bs

        val_stats = _eval_val()
        ep_sec = time.perf_counter() - t_ep
        row_stat: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(ep_loss / seen, 6),
            "train_cosine_128": round(ep_cos / seen, 5),
            **val_stats,
            "epoch_sec": round(ep_sec, 1),
            "lr_end": round(float(scheduler.get_last_lr()[0]), 7),
        }
        history.append(row_stat)
        improved = ""
        if val_stats["val_loss"] < best_val_loss:
            best_val_loss = val_stats["val_loss"]
            save_student_checkpoint(student, best_ckpt, {**row_stat, **arch_info})
            improved = " [BEST]"

        print(
            f"[lite-lab/distill] Epoch {epoch}/{tr.epochs} ({ep_sec:.1f}s): "
            f"train_loss={row_stat['train_loss']:.5f} train_cos={row_stat['train_cosine_128']:.4f} "
            f"| val_loss={val_stats['val_loss']:.5f} val_cos={val_stats['val_cosine_128']:.4f} "
            f"val_rel={val_stats['val_rel_mse']:.5f}{improved}",
            file=sys.stderr,
            flush=True,
        )

    total_train_sec = time.perf_counter() - t_train_start

    # Load strictly best validation checkpoint and run official benchmark suite (zero leakage)
    best_student, best_meta = load_student_checkpoint(best_ckpt)
    print(
        f"[lite-lab/distill] Evaluating best checkpoint (epoch={best_meta.get('epoch')}) "
        f"on official 4-domain benchmark suite...",
        file=sys.stderr,
        flush=True,
    )
    bench_results = evaluate_student_on_benchmarks(cfg, best_student, tokenizer, prompts)

    report: dict[str, Any] = {
        "experiment_id": cfg.experiment_id,
        "stage": "4.2_distillation_pytorch",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "seed": tr.seed,
        "threads": threads,
        "total_train_sec": round(total_train_sec, 1),
        "architecture": arch_info,
        "best_checkpoint": str(best_ckpt),
        "best_epoch": best_meta.get("epoch"),
        "training_history": history,
        "benchmark_quality": bench_results,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Tier 2 lite-edge Student via distillation.")
    parser.add_argument("--config", required=True, help="Path to configs/tier2_distill.yaml.")
    args = parser.parse_args()

    cfg = load_tier2_config(Path(args.config).resolve())
    report = train_tier2_student(cfg)

    artifacts_dir = cfg.repo_root / cfg.baseline.output.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = artifacts_dir / f"tier2_distill_pytorch_{ts}.json"
    latest_file = artifacts_dir / "tier2_distill_pytorch_latest.json"

    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_file.write_text(serialized, encoding="utf-8")
    latest_file.write_text(serialized, encoding="utf-8")

    print(f"[lite-lab/distill] Report saved to {out_file}", file=sys.stderr, flush=True)
    print(serialized, file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
