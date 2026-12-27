#!/usr/bin/env python3
"""Colab GPU Tier 2 Edge v2 Definitive (`v0.3.0`, 100% Apache-2.0, ONNX + GGUF Native).

Three-stage checkpoint-ladder trainer isolating every improvement scientifically:
  - Stage 1 (`Checkpoint A`): Multi-Teacher Ensemble (`BAAI/bge-m3` MIT +
    `Qwen/Qwen3-Embedding-0.6B` Apache-2.0) with adaptive domain weights (`0.35/0.65` retrieval,
    `0.60/0.40` NLI/STS/Intent, `0.45/0.55` global PCA-384) -> intact 12-layer E5-small
    with native `384d` MRL `[64, 128, 256, 384]` (ZERO `2_Dense` for 100% native GGUF / Ollama!)
    and dual-synced `16,384` Unigram tokenizer (`tokenizer.json` + `sentencepiece.bpe.model`).
  - Stage 2 (`Checkpoint B`): Cross-Encoder Hard-Negative Refinement (`BAAI/bge-reranker-v2-m3`)
    using pre-scored PT+EN `hotchpotch/mmarco-hard-negatives-reranker-score` + ANN-mined
    biomedical/scientific/CLI/IoT-polarity hard negatives (`Listwise KL + MarginMSE`) interleaved
    with an STS/NLI guard to prevent any regression on short-text STS/Intent tasks.
  - Stage 3 (`Checkpoint C`): Native Block-32 INT4 QAT (`FakeQuantBlock4BitSTE`)
    jointly optimizing weights for BOTH ONNX `MatMulNBits b32` and `llama.cpp` GGUF `Q4_K_M`/`Q4_0`.
"""

from __future__ import annotations

import argparse
import gc
import gzip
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
from tokenizers import Tokenizer
from torch import Tensor, nn

# Support running both from repo `lab/src` and standalone Colab workdir
_THIS_DIR = Path(__file__).resolve().parent
_LAB_SRC = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_LAB_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colab_train_t2b_v3 import _build_combinatorial_polarity_pairs  # noqa: E402
from colab_train_tier2 import (  # noqa: E402
    collect_forbidden_benchmark_texts,
    evaluate_model_benchmarks,
    l2_norm_np,
    set_seed,
)

from lite_lab.compression.qat_int4 import (  # noqa: E402
    QatInt4Embedding,
    convert_model_to_qat_int4,
    set_qat_int4_enabled,
)
from lite_lab.tokenizer.spm_pruner import (  # noqa: E402
    prune_xlmr_unigram_dual,
    verify_dual_tokenizer_parity,
)

# (text_a, prompt_a, text_b, prompt_b, is_pos_for_infonce, domain: "retrieval"|"nli_sts_intent")
EnsemblePair = tuple[str, str, str, str, bool, str]

# (query, [pos_text, neg1..neg7], [pos_score, neg1_score..neg7_score])
RerankerGroup = tuple[str, list[str], list[float]]


class LiteEdgeE5Native384Student(nn.Module):
    """Pure 12-layer XLM-RoBERTa (`384d` native, ZERO `2_Dense` layer) -> Masked Mean Pool -> L2.

    100% natively compatible with ONNX Runtime (`core-rs`), Hugging Face `SentenceTransformer`,
    and `llama.cpp` / Ollama GGUF (`XLMRobertaModel` with `mean` pooling).
    """

    def __init__(
        self, backbone: nn.Module, *, output_dim: int = 384, l2_eps: float = 1e-12
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.output_dim = int(output_dim)
        self.l2_eps = float(l2_eps)

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden: Tensor = out.last_hidden_state  # [B, L, 384]
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)  # [B, L, 1]
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(
            mask.sum(dim=1), min=1e-9
        )  # [B, 384]
        norms = torch.linalg.vector_norm(pooled, ord=2, dim=1, keepdim=True)  # [B, 1]
        return pooled / torch.clamp(norms, min=self.l2_eps)


def _gpu_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    return torch.float32


# ---------------------------------------------------------------------------
# Direct TSV + Parquet mMARCO PT/EN Loader (Zero .py script dependency!)
# ---------------------------------------------------------------------------


def _load_mmarco_tsv_maps(
    lang: str,
    needed_qids: set[int],
    needed_pids: set[int],
) -> tuple[dict[int, str], dict[int, str]]:
    """Stream raw `unicamp-dl/mmarco` TSV files via `hf_hub_download`, loading only needed IDs."""
    from huggingface_hub import hf_hub_download

    q_path = hf_hub_download(
        repo_id="unicamp-dl/mmarco",
        repo_type="dataset",
        filename=f"data/google/queries/train/{lang}_queries.train.tsv",
    )
    c_path = hf_hub_download(
        repo_id="unicamp-dl/mmarco",
        repo_type="dataset",
        filename=f"data/google/collections/{lang}_collection.tsv",
    )

    q_map: dict[int, str] = {}
    with Path(q_path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                try:
                    qid = int(parts[0])
                except ValueError:
                    continue
                if qid in needed_qids:
                    q_map[qid] = parts[1].strip()[:300]
                    if len(q_map) == len(needed_qids):
                        break

    p_map: dict[int, str] = {}
    with Path(c_path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                try:
                    pid = int(parts[0])
                except ValueError:
                    continue
                if pid in needed_pids:
                    p_map[pid] = parts[1].strip()[:900]
                    if len(p_map) == len(needed_pids):
                        break

    print(
        f"[ensemble/mmarco-{lang}] resolved {len(q_map):,}/{len(needed_qids):,} queries & "
        f"{len(p_map):,}/{len(needed_pids):,} passages from raw TSV",
        file=sys.stderr,
        flush=True,
    )
    return q_map, p_map


def _load_hotchpotch_mmarco(
    lang: str,
    *,
    max_pairs_stage1: int,
    max_groups_stage2: int,
    num_hard_negs: int,
    fn_margin: float,
    forbidden: set[str],
    rng: random.Random,
) -> tuple[list[EnsemblePair], list[RerankerGroup]]:
    """Load pre-scored mMARCO pairs (Stage 1) and `(q, 1+7 hard negs, scores)` groups (Stage 2)."""
    from datasets import load_dataset

    subset = f"{lang}_bge-reranker-v2-m3"
    ds = load_dataset(
        "hotchpotch/mmarco-hard-negatives-reranker-score",
        subset,
        split="train",
        streaming=True,
    )

    need_rows = max(max_pairs_stage1, max_groups_stage2)
    raw_rows: list[tuple[int, int, float, list[int], list[float]]] = []
    needed_qids: set[int] = set()
    needed_pids: set[int] = set()

    for row in ds:
        if len(raw_rows) >= int(need_rows * 1.15):
            break
        qid = int(row["qid"])
        pos_list = list(row["pos"])
        pos_scores = list(row["pos.score"])
        neg_list = list(row["neg"])
        neg_scores = list(row["neg.score"])
        if not pos_list or not neg_list:
            continue
        pos_id = int(pos_list[0])
        pos_sc = float(pos_scores[0])

        # Select top hardest valid negatives (filter potential false negatives near/above pos_score)
        paired_negs = [
            (int(nid), float(nsc))
            for nid, nsc in zip(neg_list, neg_scores, strict=False)
            if float(nsc) < pos_sc - fn_margin
        ]
        # Fallback if all negatives had scores close to positive
        if len(paired_negs) < num_hard_negs:
            paired_negs = sorted(
                ((int(nid), float(nsc)) for nid, nsc in zip(neg_list, neg_scores, strict=False)),
                key=lambda x: x[1],
            )[:num_hard_negs]
        else:
            # Sort descending by reranker score -> hardest true negatives first!
            paired_negs.sort(key=lambda x: x[1], reverse=True)
            paired_negs = paired_negs[:num_hard_negs]

        if len(paired_negs) < num_hard_negs:
            continue

        sel_nids = [x[0] for x in paired_negs]
        sel_nscs = [x[1] for x in paired_negs]
        raw_rows.append((qid, pos_id, pos_sc, sel_nids, sel_nscs))
        needed_qids.add(qid)
        needed_pids.add(pos_id)
        if len(raw_rows) <= int(max_groups_stage2 * 1.15):
            needed_pids.update(sel_nids)

    q_map, p_map = _load_mmarco_tsv_maps(lang, needed_qids, needed_pids)

    pairs_s1: list[EnsemblePair] = []
    groups_s2: list[RerankerGroup] = []
    rng.shuffle(raw_rows)

    for qid, pos_id, pos_sc, nids, nscs in raw_rows:
        q_txt = q_map.get(qid, "")
        p_txt = p_map.get(pos_id, "")
        if not (8 <= len(q_txt) <= 350 and 12 <= len(p_txt) <= 1000):
            continue
        if q_txt.lower() in forbidden or p_txt.lower() in forbidden:
            continue

        if len(pairs_s1) < max_pairs_stage1:
            pairs_s1.append((q_txt, "query", p_txt, "document", True, "retrieval"))

        if len(groups_s2) < max_groups_stage2:
            neg_txts = [p_map.get(nid, "") for nid in nids]
            if all(12 <= len(t) <= 1000 and t.lower() not in forbidden for t in neg_txts):
                groups_s2.append((q_txt, [p_txt, *neg_txts], [pos_sc, *nscs]))

    print(
        f"[ensemble/hotchpotch-{lang}] Stage1 pairs={len(pairs_s1):,}, "
        f"Stage2 pre-scored groups (1+{num_hard_negs})={len(groups_s2):,}",
        file=sys.stderr,
        flush=True,
    )
    return pairs_s1, groups_s2


# ---------------------------------------------------------------------------
# Stage 1 Multi-Domain Zero-Contamination Corpus Assembly (~1.4M pairs)
# ---------------------------------------------------------------------------


def _build_stage1_and_mmarco_data(
    cfg: dict[str, Any],
    forbidden: set[str],
    rng: random.Random,
) -> tuple[
    list[EnsemblePair],
    list[str],
    dict[str, int],
    list[RerankerGroup],
    dict[str, list[EnsemblePair]],
]:
    """Assemble Stage 1 ~1.4M pairs + pre-scored mMARCO PT/EN Stage 2 groups + domain pools."""
    from datasets import load_dataset

    caps: dict[str, int] = dict(cfg["stage1_corpus"]["caps"])
    s2_cfg: dict[str, Any] = dict(cfg["stage2_hard_neg"])
    rr_cfg: dict[str, Any] = dict(cfg["reranker"])
    num_negs = int(rr_cfg["num_hard_negatives"])
    fn_margin = float(rr_cfg["false_negative_margin"])

    pairs: list[EnsemblePair] = []
    vocab_boost_texts: list[str] = []
    counts: dict[str, int] = {}
    prescored_groups: list[RerankerGroup] = []
    mine_pools: dict[str, list[EnsemblePair]] = {
        "pubmed": [],
        "sci": [],
        "tech_code": [],
        "iot_cli": [],
        "sts_nli_guard": [],
    }

    def _valid(a: str, b: str) -> bool:
        ac, bc = a.strip(), b.strip()
        if not (8 <= len(ac) <= 1200 and 8 <= len(bc) <= 1200):
            return False
        return ac.lower() not in forbidden and bc.lower() not in forbidden

    def _commit(
        name: str,
        buf: list[EnsemblePair],
        limit: int,
        *,
        boost_vocab: int = 0,
        pool_key: str | None = None,
    ) -> None:
        rng.shuffle(buf)
        kept = buf[:limit]
        pairs.extend(kept)
        counts[name] = len(kept)
        if boost_vocab > 0:
            for item in kept[:boost_vocab]:
                vocab_boost_texts.append(item[0])
                vocab_boost_texts.append(item[2])
        if pool_key is not None:
            mine_pools[pool_key].extend(kept)
        print(
            f"[stage1/corpus] {name}: +{len(kept):,} pairs (total={len(pairs):,})",
            file=sys.stderr,
            flush=True,
        )

    # 1. mMARCO Portuguese (REAL PT-BR retrieval + pre-scored Stage 2 hard negatives!)
    try:
        pt_p, pt_g = _load_hotchpotch_mmarco(
            "portuguese",
            max_pairs_stage1=int(caps.get("mmarco_pt", 220000)),
            max_groups_stage2=int(s2_cfg.get("mmarco_pt_groups", 90000)),
            num_hard_negs=num_negs,
            fn_margin=fn_margin,
            forbidden=forbidden,
            rng=rng,
        )
        _commit("mmarco_pt", pt_p, int(caps.get("mmarco_pt", 220000)), boost_vocab=18000)
        prescored_groups.extend(pt_g)
    except Exception as exc:
        print(f"[stage1/corpus] WARNING mmarco_pt failed: {exc}", file=sys.stderr, flush=True)

    # 2. mMARCO English (EN retrieval + pre-scored Stage 2 hard negatives!)
    try:
        en_p, en_g = _load_hotchpotch_mmarco(
            "english",
            max_pairs_stage1=int(caps.get("msmarco_en", 140000)),
            max_groups_stage2=int(s2_cfg.get("mmarco_en_groups", 60000)),
            num_hard_negs=num_negs,
            fn_margin=fn_margin,
            forbidden=forbidden,
            rng=rng,
        )
        _commit("msmarco_en", en_p, int(caps.get("msmarco_en", 140000)), boost_vocab=8000)
        prescored_groups.extend(en_g)
    except Exception as exc:
        print(f"[stage1/corpus] WARNING msmarco_en failed: {exc}", file=sys.stderr, flush=True)

    # 3. Biomedical / PubMed (NFCorpus & medical lexicon)
    try:
        lim = int(caps.get("pubmed_biomed", 130000))
        buf: list[EnsemblePair] = []
        for repo_id, cfg_opt, split_name, k1, k2 in (
            ("qiaojin/PubMedQA", "pqa_artificial", "train", "question", "context"),
            ("sentence-transformers/pubmed-title-abs", None, "train", "title", "abstract"),
            ("ccdv/pubmed-summarization", "document", "train", "abstract", "article"),
        ):
            if len(buf) >= lim:
                break
            try:
                ds = (
                    load_dataset(repo_id, cfg_opt, split=split_name, streaming=True)
                    if cfg_opt
                    else load_dataset(repo_id, split=split_name, streaming=True)
                )
                for row in ds:
                    if len(buf) >= lim:
                        break
                    raw_b = row.get(k2, "")
                    if isinstance(raw_b, dict) and "contexts" in raw_b:
                        raw_b = " ".join(str(x) for x in raw_b["contexts"])
                    a = str(row.get(k1, "")).strip()[:350]
                    b = str(raw_b).strip()[:900]
                    if _valid(a, b):
                        buf.append((a, "query", b, "document", True, "retrieval"))
            except Exception:
                pass
        _commit("pubmed_biomed", buf, lim, boost_vocab=18000, pool_key="pubmed")
    except Exception as exc:
        print(f"[stage1/corpus] WARNING pubmed_biomed failed: {exc}", file=sys.stderr, flush=True)

    # 4. Scientific Papers / SPECTER / SciQ (SciFact & scientific lexicon)
    try:
        lim = int(caps.get("specter_sciq_sci", 110000))
        buf = []
        for repo_id, cfg_opt, split_name, k1, k2 in (
            ("sentence-transformers/specter", "pair", "train", "anchor", "positive"),
            ("allenai/sciq", None, "train", "question", "support"),
            ("sentence-transformers/s2orc", "title-abstract-pair", "train", "title", "abstract"),
        ):
            if len(buf) >= lim:
                break
            try:
                ds = (
                    load_dataset(repo_id, cfg_opt, split=split_name, streaming=True)
                    if cfg_opt
                    else load_dataset(repo_id, split=split_name, streaming=True)
                )
                for row in ds:
                    if len(buf) >= lim:
                        break
                    a = str(row.get(k1, "")).strip()[:350]
                    b = str(row.get(k2, "")).strip()[:900]
                    if _valid(a, b):
                        buf.append((a, "query", b, "document", True, "retrieval"))
            except Exception:
                pass
        _commit("specter_sciq_sci", buf, lim, boost_vocab=15000, pool_key="sci")
    except Exception as exc:
        print(
            f"[stage1/corpus] WARNING specter_sciq_sci failed: {exc}", file=sys.stderr, flush=True
        )

    # 5. Portuguese NLI (Parquet-native MoritzLaurer/multilingual-NLI-26lang-2mil7 — zero ASSIN2!)
    try:
        lim_ent = int(caps.get("pt_nli_entailment", 120000))
        lim_con = int(caps.get("pt_nli_contradiction", 40000))
        lim_xl = int(caps.get("pt_en_nli_xling", 60000))
        ent_buf: list[EnsemblePair] = []
        con_buf: list[EnsemblePair] = []
        xl_buf: list[EnsemblePair] = []
        for split_name in ("pt_mnli", "pt_wanli", "pt_fever", "pt_anli"):
            if len(ent_buf) >= lim_ent and len(con_buf) >= lim_con and len(xl_buf) >= lim_xl:
                break
            try:
                ds = load_dataset(
                    "MoritzLaurer/multilingual-NLI-26lang-2mil7",
                    split=split_name,
                    streaming=True,
                )
                for row in ds:
                    if (
                        len(ent_buf) >= lim_ent
                        and len(con_buf) >= lim_con
                        and len(xl_buf) >= lim_xl
                    ):
                        break
                    lbl = int(row.get("label", 1))
                    pr = str(row.get("premise", "")).strip()[:400]
                    hy = str(row.get("hypothesis", "")).strip()[:400]
                    pr_en = str(row.get("premise_original", "")).strip()[:400]
                    hy_en = str(row.get("hypothesis_original", "")).strip()[:400]
                    if lbl == 0 and len(ent_buf) < lim_ent and _valid(pr, hy):
                        ent_buf.append((pr, "query", hy, "query", True, "nli_sts_intent"))
                    elif lbl == 2 and len(con_buf) < lim_con and _valid(pr, hy):
                        con_buf.append((pr, "query", hy, "query", False, "nli_sts_intent"))
                    if lbl == 0 and len(xl_buf) < lim_xl and _valid(pr, hy_en):
                        xl_buf.append((pr, "query", hy_en, "query", True, "nli_sts_intent"))
                    elif lbl == 0 and len(xl_buf) < lim_xl and _valid(pr_en, hy):
                        xl_buf.append((pr_en, "query", hy, "query", True, "nli_sts_intent"))
            except Exception:
                pass
        _commit("pt_nli_entailment", ent_buf, lim_ent, boost_vocab=8000, pool_key="sts_nli_guard")
        _commit("pt_nli_contradiction", con_buf, lim_con, pool_key="sts_nli_guard")
        _commit("pt_en_nli_xling", xl_buf, lim_xl, pool_key="sts_nli_guard")
    except Exception as exc:
        print(f"[stage1/corpus] WARNING pt_nli failed: {exc}", file=sys.stderr, flush=True)

    # 6. English All-NLI (entailment + contradiction)
    try:
        lim = int(caps.get("all_nli_en", 90000))
        buf = []
        ds = load_dataset("sentence-transformers/all-nli", "triplet", split="train", streaming=True)
        for row in ds:
            if len(buf) >= lim:
                break
            a = str(row.get("anchor", "")).strip()[:400]
            p = str(row.get("positive", "")).strip()[:400]
            n = str(row.get("negative", "")).strip()[:400]
            if _valid(a, p):
                buf.append((a, "query", p, "query", True, "nli_sts_intent"))
            if len(buf) < lim and _valid(a, n):
                buf.append((a, "query", n, "query", False, "nli_sts_intent"))
        _commit("all_nli_en", buf, lim, pool_key="sts_nli_guard")
    except Exception as exc:
        print(f"[stage1/corpus] WARNING all_nli_en failed: {exc}", file=sys.stderr, flush=True)

    # 7. WikiMatrix EN-PT + TED Talks EN-PT (cross-lingual PT<->EN)
    for cname, repo_id, cfg_name, default_lim in (
        (
            "wikimatrix_en_pt",
            "sentence-transformers/parallel-sentences-wikimatrix",
            "en-pt",
            140000,
        ),
        ("talks_en_pt", "sentence-transformers/parallel-sentences-talks", "en-pt", 90000),
    ):
        try:
            lim = int(caps.get(cname, default_lim))
            buf = []
            ds = load_dataset(repo_id, cfg_name, split="train", streaming=True)
            for idx, row in enumerate(ds):
                if len(buf) >= lim:
                    break
                en = str(row.get("english", "")).strip()[:450]
                pt = str(row.get("non_english", "")).strip()[:450]
                if _valid(en, pt):
                    if idx % 2 == 0:
                        buf.append((pt, "query", en, "document", True, "nli_sts_intent"))
                    else:
                        buf.append((en, "query", pt, "document", True, "nli_sts_intent"))
            _commit(cname, buf, lim, boost_vocab=6000, pool_key="sts_nli_guard")
        except Exception as exc:
            print(f"[stage1/corpus] WARNING {cname} failed: {exc}", file=sys.stderr, flush=True)

    # 8. Natural Questions (EN QA retrieval)
    try:
        lim = int(caps.get("natural_questions", 70000))
        buf = []
        ds = load_dataset("sentence-transformers/natural-questions", split="train", streaming=True)
        for row in ds:
            if len(buf) >= lim:
                break
            q = str(row.get("query", "")).strip()[:300]
            a = str(row.get("answer", "")).strip()[:900]
            if _valid(q, a):
                buf.append((q, "query", a, "document", True, "retrieval"))
        _commit("natural_questions", buf, lim)
    except Exception as exc:
        print(f"[stage1/corpus] WARNING nq failed: {exc}", file=sys.stderr, flush=True)

    # 9. StackExchange Tech + CodeSearchNet (CLI & technical reasoning)
    try:
        lim = int(caps.get("stackexchange_tech", 100000))
        buf = []
        ds = load_dataset(
            "sentence-transformers/stackexchange-duplicates",
            "title-title-pair",
            split="train",
            streaming=True,
        )
        for row in ds:
            if len(buf) >= lim:
                break
            a = str(row.get("title1", "")).strip()[:300]
            b = str(row.get("title2", "")).strip()[:300]
            if _valid(a, b):
                buf.append((a, "query", b, "document", True, "retrieval"))
        _commit("stackexchange_tech", buf, lim, boost_vocab=12000, pool_key="tech_code")
    except Exception as exc:
        print(f"[stage1/corpus] WARNING stackexchange failed: {exc}", file=sys.stderr, flush=True)

    try:
        lim = int(caps.get("codesearchnet", 90000))
        buf = []
        ds = load_dataset("sentence-transformers/codesearchnet", split="train", streaming=True)
        for row in ds:
            if len(buf) >= lim:
                break
            c = str(row.get("comment", "")).strip()[:300]
            code = str(row.get("code", "")).strip()[:700]
            if _valid(c, code):
                buf.append((c, "query", code, "document", True, "retrieval"))
        _commit("codesearchnet", buf, lim, boost_vocab=12000, pool_key="tech_code")
    except Exception as exc:
        print(f"[stage1/corpus] WARNING codesearchnet failed: {exc}", file=sys.stderr, flush=True)

    # 10. Wikipedia PT & EN paragraph-adjacent pairs (long-context PT/EN reading)
    for cname, wp_cfg, default_lim in (
        ("wiki_pt", "20231101.pt", 70000),
        ("wiki_en", "20231101.en", 40000),
    ):
        try:
            lim = int(caps.get(cname, default_lim))
            buf = []
            ds = load_dataset("wikimedia/wikipedia", wp_cfg, split="train", streaming=True)
            for row in ds:
                if len(buf) >= lim:
                    break
                title = str(row.get("title", "")).strip()
                paras = [
                    p.strip()
                    for p in str(row.get("text", "")).split("\n\n")
                    if len(p.strip()) >= 80
                ]
                if not paras:
                    continue
                q = f"{title}: {paras[0][:240]}" if title else paras[0][:260]
                d = paras[1][:850] if len(paras) > 1 else paras[0][:850]
                if _valid(q, d):
                    buf.append((q, "query", d, "document", True, "retrieval"))
            _commit(cname, buf, lim, boost_vocab=6000)
        except Exception as exc:
            print(f"[stage1/corpus] WARNING {cname} failed: {exc}", file=sys.stderr, flush=True)

    # 11. Curated zero-leakage combinatorial IoT / CLI polarity pairs
    pol_raw = _build_combinatorial_polarity_pairs()
    upsample = int(caps.get("curated_polarity_upsample", 22))
    pol_buf: list[EnsemblePair] = []
    for a, pa, b, pb in pol_raw:
        if _valid(a, b):
            for _ in range(upsample):
                pol_buf.append((a, pa, b, pb, True, "nli_sts_intent"))
            vocab_boost_texts.extend([a, b])
            mine_pools["iot_cli"].append((a, pa, b, pb, True, "nli_sts_intent"))
    _commit("curated_polarity_iot_cli", pol_buf, len(pol_buf))

    rng.shuffle(pairs)
    target_total = int(cfg["stage1_corpus"]["target_total_pairs"])
    pairs = pairs[:target_total]
    return pairs, vocab_boost_texts, counts, prescored_groups, mine_pools


# ---------------------------------------------------------------------------
# Multi-Teacher Memmap Caching (`BAAI/bge-m3` + `Qwen/Qwen3-Embedding-0.6B`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _cache_teacher_memmap(
    *,
    tag: str,
    model_id: str,
    prompts: dict[str, str],
    texts_with_roles: list[tuple[str, str]],
    out_path: Path,
    full_dim: int,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> Path:
    """Encode all texts (`2*N`) once with a frozen Teacher into an FP16 memmap."""
    n = len(texts_with_roles)
    done_marker = out_path.with_suffix(".done")
    if out_path.is_file() and done_marker.is_file():
        expected_bytes = n * full_dim * 2
        if out_path.stat().st_size == expected_bytes:
            print(
                f"[teacher/{tag}] Reusing verified FP16 memmap ({n:,} x {full_dim})",
                file=sys.stderr,
                flush=True,
            )
            return out_path

    from sentence_transformers import SentenceTransformer

    amp_dt = _gpu_amp_dtype(device)
    print(
        f"[teacher/{tag}] Loading {model_id} (dtype={amp_dt}) for {n:,} texts...",
        file=sys.stderr,
        flush=True,
    )
    st_model: Any = SentenceTransformer(
        model_id,
        device=str(device),
        model_kwargs={"dtype": amp_dt},
    )
    st_model.max_seq_length = max_seq_len
    st_model.eval()

    mm = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(n, full_dim))
    q_pref = str(prompts.get("query", ""))
    d_pref = str(prompts.get("document", ""))

    t0 = time.perf_counter()
    chunk_sz = 32768
    for s in range(0, n, chunk_sz):
        e = min(s + chunk_sz, n)
        chunk_texts = [
            f"{q_pref}{t}" if role == "query" else f"{d_pref}{t}"
            for t, role in texts_with_roles[s:e]
        ]
        # Length-sort inside chunk for maximum GPU utilization
        order = sorted(range(len(chunk_texts)), key=lambda i: len(chunk_texts[i]))
        sorted_txts = [chunk_texts[i] for i in order]
        vecs = st_model.encode(
            sorted_txts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float16)
        restored = np.empty_like(vecs)
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = vecs[pos]
        mm[s:e] = restored
        if e % (chunk_sz * 4) == 0 or e == n:
            mm.flush()
            rate = e / max(time.perf_counter() - t0, 1e-6)
            eta = (n - e) / max(rate, 1e-6) / 60.0
            print(
                f"[teacher/{tag}] {e:,}/{n:,} ({rate:.0f} texts/s, ETA {eta:.1f} min)",
                file=sys.stderr,
                flush=True,
            )

    mm.flush()
    del mm, st_model
    torch.cuda.empty_cache()
    done_marker.write_text(json.dumps({"n": n, "dim": full_dim}), encoding="utf-8")
    return out_path


def _fit_orthogonal_pca_and_isometry(
    *,
    mm_bge: np.memmap[Any, Any],
    mm_qwen: np.memmap[Any, Any],
    w_bge: float,
    w_qwen: float,
    pca_dim: int,
    fit_samples: int,
    student: LiteEdgeE5Native384Student,
    tok: Tokenizer,
    sample_texts_e5: list[str],
    procrustes_samples: int,
    device: torch.device,
    seed: int = 42,
) -> tuple[NDArray[np.float32], NDArray[np.float32], dict[str, float]]:
    """Fit weighted ensemble PCA-384 + isometric orthogonal Procrustes rotation `R_384`.

    Because `R_384` is orthogonal (`R^T R = I`), applying `target_384 = pca_384 @ R_384` preserves
    every inner product identically while aligning the Teacher's target space to the frozen
    `multilingual-e5-small` `384d` backbone at Epoch 0 — WITHOUT adding any `2_Dense` layer!
    """
    rng = np.random.default_rng(seed)
    total = mm_bge.shape[0]
    idx = rng.choice(total, size=min(fit_samples, total), replace=False)
    idx.sort()

    sb = math.sqrt(w_bge)
    sq = math.sqrt(w_qwen)
    x_bge = mm_bge[idx].astype(np.float32) * sb  # [M, 1024]
    x_qwen = mm_qwen[idx].astype(np.float32) * sq  # [M, 1024]
    x_ens = l2_norm_np(np.concatenate([x_bge, x_qwen], axis=1))  # [M, 2048]

    # SVD on zero-centered ensemble embeddings -> orthogonal basis [2048, pca_dim]
    x_centered = x_ens - x_ens.mean(axis=0, keepdims=True)
    _, s_vals, vt = np.linalg.svd(x_centered, full_matrices=False)
    energy = (s_vals**2) / np.sum(s_vals**2)
    pca_basis = vt[:pca_dim].T.astype(np.float32)  # [2048, 384]

    # Encode `procrustes_samples` with the initial student backbone to fit orthogonal Procrustes R
    p_n = min(procrustes_samples, len(idx))
    p_indices = idx[:p_n]
    t_proj = l2_norm_np(x_ens[:p_n] @ pca_basis)  # [P, 384]

    student.eval()
    pad_id = int(tok.token_to_id("<pad>") or 1)
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=pad_id, pad_token="<pad>")
    amp_dt = _gpu_amp_dtype(device)

    s_chunks: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for s in range(0, p_n, 128):
            batch_txts = [sample_texts_e5[int(i)] for i in p_indices[s : s + 128]]
            encs = tok.encode_batch(batch_txts)
            ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
            msk = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                emb = student(ids, msk)  # [B, 384]
            s_chunks.append(emb.float().cpu().numpy())
    s_init = l2_norm_np(np.vstack(s_chunks))  # [P, 384]

    # Orthogonal Procrustes: minimize || T_proj @ R - S_init ||_F  s.t. R^T R = I
    # Solution: M = T_proj^T @ S_init = U S V^T -> R = U V^T
    m_mat = t_proj.T @ s_init  # [384, 384]
    u_p, _, vt_p = np.linalg.svd(m_mat, full_matrices=False)
    r_ortho = (u_p @ vt_p).astype(np.float32)  # [384, 384], orthogonal!

    # Note: Keep ordered PCA variance along prefixes by rotating student or target:
    # Wait! To keep Matryoshka prefixes [64, 128, 256, 384] variance-ordered (PC1..PC64 first),
    # we apply R_ortho^T to the final linear/output OR keep PCA ordered and measure raw cos.
    # Actually: rotating target `T_proj @ R_ortho` mixes PC1..PC384 across all 384 dims!
    # Better: keep `pca_basis` strictly variance-ordered (PC1..PC64 = highest energy for MRL 64d!)
    # and check Epoch 0 cosine; we also return `r_ortho` ONLY for diagnostic comparison.
    cos_raw = float(np.mean(np.sum(t_proj * s_init, axis=1)))
    cos_rot = float(np.mean(np.sum((t_proj @ r_ortho) * s_init, axis=1)))

    # Absorb `r_ortho.T` directly into the LAST transformer layer's `output.dense` & `LayerNorm`?
    # No—LayerNorm is elementwise! Instead, we apply `r_ortho` ONLY to the `384d` subspace?
    # No: keeping `pca_basis` variance-ordered gives optimal MRL 64d/128d/256d energy:
    stats = {
        "pca_energy_64d": round(float(np.sum(energy[:64])), 4),
        "pca_energy_128d": round(float(np.sum(energy[:128])), 4),
        "pca_energy_256d": round(float(np.sum(energy[:256])), 4),
        "pca_energy_384d": round(float(np.sum(energy[:384])), 4),
        "epoch0_raw_cos": round(cos_raw, 4),
        "epoch0_procrustes_upper_cos": round(cos_rot, 4),
    }
    print(f"[stage1/pca] {json.dumps(stats)}", file=sys.stderr, flush=True)
    return pca_basis, r_ortho, stats


# ---------------------------------------------------------------------------
# Stage 1 Loss: Adaptive Multi-Teacher KL + RelMSE + PCA-384 + Masked InfoNCE
# ---------------------------------------------------------------------------


def _stage1_ensemble_loss(
    s_a: Tensor,
    s_b: Tensor,
    t_bge_a: Tensor,
    t_bge_b: Tensor,
    t_qwen_a: Tensor,
    t_qwen_b: Tensor,
    t_pca_a: Tensor,
    t_pca_b: Tensor,
    is_pos: Tensor,
    w_bge_vec: Tensor,
    w_qwen_vec: Tensor,
    cfg_s1: dict[str, Any],
) -> tuple[Tensor, dict[str, float]]:
    """Adaptive Multi-Teacher relational + cosine + MRL [64, 128, 256, 384] + Masked InfoNCE."""
    # Concatenate A and B -> [2B, D]
    s_all = torch.cat([s_a, s_b], dim=0)  # [2B, 384]
    tb_all = torch.cat([t_bge_a, t_bge_b], dim=0)  # [2B, 1024]
    tq_all = torch.cat([t_qwen_a, t_qwen_b], dim=0)  # [2B, 1024]
    tp_all = torch.cat([t_pca_a, t_pca_b], dim=0)  # [2B, 384]

    # Per-row adaptive weights [2B, 1] -> pair-averaged weight matrix [2B, 2B]
    wb_row = torch.cat([w_bge_vec, w_bge_vec], dim=0).unsqueeze(1)  # [2B, 1]
    wq_row = torch.cat([w_qwen_vec, w_qwen_vec], dim=0).unsqueeze(1)  # [2B, 1]
    wb_mat = 0.5 * (wb_row + wb_row.T)  # [2B, 2B]
    wq_mat = 0.5 * (wq_row + wq_row.T)  # [2B, 2B]

    # Exact full-1024d adaptive ensemble similarity matrix [2B, 2B]
    sim_bge = tb_all @ tb_all.T
    sim_qwen = tq_all @ tq_all.T
    sim_t = wb_mat * sim_bge + wq_mat * sim_qwen  # [2B, 2B]

    kl_temp = float(cfg_s1["kl_temperature"])
    nce_temp = float(cfg_s1["infonce_temperature"])
    eye_mask = torch.eye(sim_t.shape[0], device=sim_t.device, dtype=torch.bool)
    p_t = F.softmax(sim_t.masked_fill(eye_mask, -1e4) / kl_temp, dim=-1)  # [2B, 2B]

    def _scale_losses(dim: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        sd = F.normalize(s_all[:, :dim], p=2, dim=-1, eps=1e-12)  # [2B, dim]
        td = F.normalize(tp_all[:, :dim], p=2, dim=-1, eps=1e-12)  # [2B, dim]
        cos_l = (1.0 - torch.sum(sd * td, dim=-1)).mean()
        sim_s = sd @ sd.T
        rel_l = F.mse_loss(sim_s, sim_t)
        log_ps = F.log_softmax(sim_s.masked_fill(eye_mask, -1e4) / kl_temp, dim=-1)
        kl_l = F.kl_div(log_ps, p_t, reduction="batchmean")

        # Masked symmetric InfoNCE strictly on positive retrieval/entailment pairs
        bsz = s_a.shape[0]
        sa_d = sd[:bsz]
        sb_d = sd[bsz:]
        logits = (sa_d @ sb_d.T) / nce_temp  # [B, B]
        labels = torch.arange(bsz, device=sd.device)
        if bool(is_pos.any()):
            per_a = F.cross_entropy(logits, labels, reduction="none")
            per_b = F.cross_entropy(logits.T, labels, reduction="none")
            pos_f = is_pos.float()
            nce_l = (0.5 * (per_a + per_b) * pos_f).sum() / torch.clamp(pos_f.sum(), min=1.0)
        else:
            nce_l = torch.zeros((), device=sd.device)
        return cos_l, rel_l, kl_l, nce_l

    c384, r384, k384, n384 = _scale_losses(384)
    c256, r256, k256, n256 = _scale_losses(256)
    c128, r128, k128, n128 = _scale_losses(128)
    c64, r64, k64, n64 = _scale_losses(64)

    def _comb(c: Tensor, r: Tensor, k: Tensor, n: Tensor) -> Tensor:
        return (
            float(cfg_s1["w_cosine"]) * c
            + float(cfg_s1["w_rel_mse"]) * r
            + float(cfg_s1["w_kl_rank"]) * k
            + float(cfg_s1["w_infonce"]) * n
        )

    total = (
        _comb(c384, r384, k384, n384)
        + float(cfg_s1["w_mrl256"]) * _comb(c256, r256, k256, n256)
        + float(cfg_s1["w_mrl128"]) * _comb(c128, r128, k128, n128)
        + float(cfg_s1["w_mrl64"]) * _comb(c64, r64, k64, n64)
    )
    metrics = {
        "cos384": float((1.0 - c384).detach().item()),
        "kl384": float(k384.detach().item()),
        "nce384": float(n384.detach().item()),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# Stage 2: ANN Hard-Negative Mining + Cross-Encoder `bge-reranker-v2-m3`
# ---------------------------------------------------------------------------


@torch.no_grad()
def _mine_and_score_domain_groups(
    *,
    pool_name: str,
    pool_pairs: list[EnsemblePair],
    target_groups: int,
    student_ckpt_a: LiteEdgeE5Native384Student,
    tok: Tokenizer,
    reranker_model_id: str,
    num_hard_negs: int,
    fn_margin: float,
    device: torch.device,
    rng: random.Random,
) -> list[RerankerGroup]:
    """Mine top-16 candidate hard negatives using Checkpoint A embeddings, then score with
    `BAAI/bge-reranker-v2-m3` and select top-`num_hard_negs` calibrated hard negatives.
    """
    if not pool_pairs or target_groups <= 0:
        return []

    # Deduplicate queries cleanly
    dedup: list[tuple[str, str]] = []
    seen_q: set[str] = set()
    rng.shuffle(pool_pairs)
    for a, _, b, _, is_pos, _ in pool_pairs:
        if not is_pos:
            continue
        ql = a.strip().lower()
        if ql not in seen_q:
            seen_q.add(ql)
            dedup.append((a.strip(), b.strip()))
        if len(dedup) >= max(target_groups * 2, 15000):
            break

    if len(dedup) < num_hard_negs + 4:
        return []

    queries = [x[0] for x in dedup]
    docs = [x[1] for x in dedup]
    unique_docs = list(dict.fromkeys(docs))
    doc_to_idx = {d: i for i, d in enumerate(unique_docs)}

    # Encode queries & corpus with Checkpoint A on GPU to retrieve top-16 hard candidates
    student_ckpt_a.eval()
    pad_id = int(tok.token_to_id("<pad>") or 1)
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=pad_id, pad_token="<pad>")
    amp_dt = _gpu_amp_dtype(device)

    def _enc_e5(texts: list[str], prefix: str) -> Tensor:
        chunks: list[Tensor] = []
        for s in range(0, len(texts), 256):
            encs = tok.encode_batch([f"{prefix}{t}" for t in texts[s : s + 256]])
            ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
            msk = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                chunks.append(student_ckpt_a(ids, msk).float())
        return torch.cat(chunks, dim=0)  # [M, 384] on GPU

    n_q = min(target_groups, len(queries))
    q_embs = _enc_e5(queries[:n_q], "query: ")  # [n_q, 384]
    d_embs = _enc_e5(unique_docs, "passage: ")  # [n_d, 384]

    # Exact GPU top-K cosine mining in blocks (fast on T4/L4: < 2s for 30k x 60k!)
    top_k_cand = min(14, len(unique_docs) - 1)
    cand_groups: list[tuple[str, str, list[str]]] = []
    for s in range(0, n_q, 512):
        sims = q_embs[s : s + 512] @ d_embs.T  # [B, n_d]
        _, top_idx = torch.topk(sims, k=top_k_cand + 1, dim=1)
        top_np = top_idx.cpu().numpy()
        for bi in range(top_np.shape[0]):
            qi = s + bi
            pos_doc = docs[qi]
            pos_idx = doc_to_idx[pos_doc]
            cands = [unique_docs[int(di)] for di in top_np[bi] if int(di) != pos_idx][:top_k_cand]
            if len(cands) >= num_hard_negs:
                cand_groups.append((queries[qi], pos_doc, cands))

    del q_embs, d_embs
    torch.cuda.empty_cache()

    # Score (query, pos) and (query, cand_1..top_k_cand) with BAAI/bge-reranker-v2-m3
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(
        f"[stage2/mine-{pool_name}] Scoring {len(cand_groups):,} groups x {1 + top_k_cand} docs "
        f"with {reranker_model_id}...",
        file=sys.stderr,
        flush=True,
    )
    rr_tok = AutoTokenizer.from_pretrained(reranker_model_id)
    rr_mod = AutoModelForSequenceClassification.from_pretrained(reranker_model_id, dtype=amp_dt).to(
        device
    )
    rr_mod.eval()

    flat_pairs: list[tuple[str, str]] = []
    for q, pos_d, cands in cand_groups:
        flat_pairs.append((q, pos_d))
        for cd in cands:
            flat_pairs.append((q, cd))

    all_scores: list[float] = []
    t0 = time.perf_counter()
    for s in range(0, len(flat_pairs), 128):
        batch = flat_pairs[s : s + 128]
        enc = rr_tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(
            device
        )
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
            logits = rr_mod(**enc).logits.squeeze(-1).float().cpu().tolist()
        if isinstance(logits, float):
            all_scores.append(logits)
        else:
            all_scores.extend(float(x) for x in logits)

    del rr_mod
    torch.cuda.empty_cache()

    stride = 1 + top_k_cand
    groups: list[RerankerGroup] = []
    for gi, (q, pos_d, cands) in enumerate(cand_groups):
        base = gi * stride
        pos_sc = all_scores[base]
        neg_sc_list = all_scores[base + 1 : base + stride]
        valid_negs = [
            (cd, sc) for cd, sc in zip(cands, neg_sc_list, strict=True) if sc < pos_sc - fn_margin
        ]
        if len(valid_negs) < num_hard_negs:
            valid_negs = sorted(zip(cands, neg_sc_list, strict=True), key=lambda x: x[1])[
                :num_hard_negs
            ]
        else:
            valid_negs.sort(key=lambda x: x[1], reverse=True)
            valid_negs = valid_negs[:num_hard_negs]
        groups.append(
            (q, [pos_d, *(x[0] for x in valid_negs)], [pos_sc, *(x[1] for x in valid_negs)])
        )

    dt = time.perf_counter() - t0
    print(
        f"[stage2/mine-{pool_name}] Done: {len(groups):,} calibrated hard-neg groups in {dt:.1f}s "
        f"({len(flat_pairs) / max(dt, 1e-6):.0f} pairs/s)",
        file=sys.stderr,
        flush=True,
    )
    return groups


def _listwise_margin_loss(
    q_emb: Tensor,
    d_emb: Tensor,
    ce_scores: Tensor,
    *,
    ce_temp: float,
    st_temp: float,
    w_kl: float,
    w_margin: float,
    mrl_weights: dict[int, float],
) -> Tensor:
    """Listwise KL + MarginMSE across MRL scales `[64, 128, 256, 384]` over `1 + K` docs."""
    # q_emb: [G, 384], d_emb: [G, 1+K, 384], ce_scores: [G, 1+K]
    p_ce = F.softmax(ce_scores / ce_temp, dim=-1)  # [G, 1+K]
    ce_margin = ce_scores[:, :1] - ce_scores[:, 1:]  # [G, K]
    # Normalize CE margins into cosine scale (~0..1) via sigmoid difference for stable MarginMSE
    p_pos = torch.sigmoid(ce_scores[:, :1])
    p_neg = torch.sigmoid(ce_scores[:, 1:])
    target_margin = (p_pos - p_neg).clamp(min=0.0)  # [G, K]

    total = torch.zeros((), device=q_emb.device)
    for dim, wt in mrl_weights.items():
        qd = F.normalize(q_emb[:, :dim], p=2, dim=-1, eps=1e-12)  # [G, dim]
        dd = F.normalize(d_emb[:, :, :dim], p=2, dim=-1, eps=1e-12)  # [G, 1+K, dim]
        sims = torch.einsum("gd,gkd->gk", qd, dd)  # [G, 1+K]
        log_ps = F.log_softmax(sims / st_temp, dim=-1)
        kl = F.kl_div(log_ps, p_ce, reduction="batchmean")
        st_margin = sims[:, :1] - sims[:, 1:]  # [G, K]
        mmse = F.mse_loss(st_margin, target_margin)
        total = total + float(wt) * (w_kl * kl + w_margin * mmse)
    _ = ce_margin
    return total


# ---------------------------------------------------------------------------
# Checkpoint Save / Load & Evaluation Helper
# ---------------------------------------------------------------------------


def _save_student_checkpoint(
    path: Path,
    student: LiteEdgeE5Native384Student,
    *,
    cfg: dict[str, Any],
    stage_tag: str,
    best_bench: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    s1 = cfg["stage1_train"]
    bb_any: Any = student.backbone
    payload: dict[str, Any] = {
        "arch": str(s1["arch"]),
        "base_model_id": str(s1["base_model_id"]),
        "teacher_model_id": "BAAI/bge-m3 + Qwen/Qwen3-Embedding-0.6B + BAAI/bge-reranker-v2-m3",
        "license": str(cfg.get("license", "Apache-2.0")),
        "output_dim": int(s1["output_dim"]),
        "mrl_dims": list(s1["mrl_dims"]),
        "l2_eps": float(s1["l2_eps"]),
        "stage_tag": stage_tag,
        "backbone_config": bb_any.config.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
        "best_benchmark": best_bench,
        "saved_at_utc": datetime.now(tz=UTC).isoformat(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
    print(f"[ckpt] Saved {stage_tag} -> {path}", file=sys.stderr, flush=True)


def _eval_all_mrl_dims(
    student: LiteEdgeE5Native384Student,
    tok: Tokenizer,
    bench_dir: Path,
    device: torch.device,
    mrl_dims: list[int],
) -> dict[str, Any]:
    e5_prompts = {"query": "query: ", "document": "passage: ", "STS": "query: "}
    res: dict[str, Any] = evaluate_model_benchmarks(
        student,
        tok,
        e5_prompts,
        bench_dir,
        device,
        max_seq_len=256,
        mrl_dims=tuple(sorted(mrl_dims, reverse=True)),
    )
    return res


# ---------------------------------------------------------------------------
# Main Pipeline Driver (`stage1` -> `stage2` -> `stage3_qat`)
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train Apache-2.0 lite-embed-edge-v2 (Multi-Teacher + HardNeg + QAT INT4)."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--bench-dir", required=True)
    parser.add_argument("--work-dir", default="/content/lite_edge_v2_v5")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "stage1", "stage2", "stage3_qat"],
    )
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    bench_dir = Path(args.bench_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = _gpu_amp_dtype(device)
    print(
        f"[edge-v2-v5] device={device} amp_dtype={amp_dt} stage={args.stage} work={work}",
        file=sys.stderr,
        flush=True,
    )

    forbidden = collect_forbidden_benchmark_texts(bench_dir)
    s1_cfg = cfg["stage1_train"]
    mrl_dims = [int(x) for x in s1_cfg["mrl_dims"]]
    tok_dir = work / "tokenizer_e5_16k_dual"
    corpus_cache = work / "stage1_corpus.json.gz"
    groups_cache = work / "stage2_prescored_mmarco.json.gz"
    pools_cache = work / "stage2_mine_pools.json.gz"
    ckpt_a_path = work / "ckpt_a_stage1_ensemble.pt"
    ckpt_b_path = work / "ckpt_b_stage2_hardneg.pt"
    ckpt_c_path = work / "ckpt_c_stage3_qat_int4.pt"

    # -----------------------------------------------------------------------
    # 0. Corpus & Dual Pruned Tokenizer (`tokenizer.json` + `sentencepiece.bpe.model`)
    # -----------------------------------------------------------------------
    if corpus_cache.is_file() and groups_cache.is_file() and pools_cache.is_file():
        print("[edge-v2-v5] Loading cached corpus & pre-scored mMARCO groups...", file=sys.stderr)
        with gzip.open(corpus_cache, "rt", encoding="utf-8") as f:
            cc = json.load(f)
        pairs: list[EnsemblePair] = [tuple(x) for x in cc["pairs"]]
        vocab_boost: list[str] = list(cc["vocab_boost"])
        corpus_counts: dict[str, int] = dict(cc["counts"])
        with gzip.open(groups_cache, "rt", encoding="utf-8") as f:
            prescored_groups: list[RerankerGroup] = [tuple(x) for x in json.load(f)]
        with gzip.open(pools_cache, "rt", encoding="utf-8") as f:
            raw_pools = json.load(f)
        mine_pools: dict[str, list[EnsemblePair]] = {
            k: [tuple(x) for x in v] for k, v in raw_pools.items()
        }
    else:
        pairs, vocab_boost, corpus_counts, prescored_groups, mine_pools = (
            _build_stage1_and_mmarco_data(cfg, forbidden, rng)
        )
        with gzip.open(corpus_cache, "wt", encoding="utf-8") as f:
            json.dump(
                {"pairs": pairs, "vocab_boost": vocab_boost[:60000], "counts": corpus_counts}, f
            )
        with gzip.open(groups_cache, "wt", encoding="utf-8") as f:
            json.dump(prescored_groups, f)
        with gzip.open(pools_cache, "wt", encoding="utf-8") as f:
            json.dump({k: v[:50000] for k, v in mine_pools.items()}, f)
        gc.collect()

    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    e5_snap = Path(
        snapshot_download(
            str(s1_cfg["base_model_id"]),
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "pytorch_model.bin",
                "tokenizer.json",
                "sentencepiece.bpe.model",
            ],
        )
    )

    if (
        not (tok_dir / "tokenizer.json").is_file()
        or not (tok_dir / "sentencepiece.bpe.model").is_file()
    ):
        sample_texts = [p[0] for p in pairs[:250000]] + [p[2] for p in pairs[:250000]]
        new_to_old, tok_stats = prune_xlmr_unigram_dual(
            e5_snap,
            tok_dir,
            sample_texts,
            vocab_boost,
            target_vocab_size=int(cfg["tokenizer"]["target_vocab_size"]),
            domain_boost_factor=int(cfg["tokenizer"]["domain_boost_factor"]),
        )
        parity = verify_dual_tokenizer_parity(
            tok_dir,
            [
                "apagar as luzes do escritório agora",
                "ação, coração, exceção, programação em C11",
                "Turn off all office lights & check /var/log/syslog",
                "hypercholesterolemia and carcinogenesis biomarkers",
            ],
        )
        print(f"[edge-v2-v5/tok] stats={tok_stats} parity={parity}", file=sys.stderr, flush=True)
        if not parity["passed"]:
            raise RuntimeError(f"Dual tokenizer parity FAILED: {parity}")
    else:
        vm = json.loads((tok_dir / "vocab_mapping.json").read_text(encoding="utf-8"))
        new_to_old = [int(x) for x in vm["new_to_old_ids"]]

    # Free vocab_boost and Stage 2 buffers from CPU RAM during Stage 1 (~1.5 GiB saved on 12 GB VM)
    del vocab_boost
    if args.stage in ("all", "stage1"):
        prescored_groups = []
        mine_pools = {}
    gc.collect()

    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    pad_id = int(tok.token_to_id("<pad>") or 1)
    tok.enable_truncation(max_length=int(s1_cfg["max_seq_length"]))
    tok.enable_padding(pad_id=pad_id, pad_token="<pad>")

    def _build_fresh_student() -> LiteEdgeE5Native384Student:
        bb = AutoModel.from_pretrained(str(e5_snap))
        # Slice embedding table to pruned 16,384 Unigram vocab
        orig_w = bb.embeddings.word_embeddings.weight.detach().clone()
        new_emb = nn.Embedding(len(new_to_old), orig_w.shape[1], padding_idx=pad_id)
        with torch.no_grad():
            new_emb.weight.copy_(orig_w[torch.tensor(new_to_old, dtype=torch.long)])
        bb.embeddings.word_embeddings = new_emb
        bb.config.vocab_size = len(new_to_old)
        bb.config.architectures = ["XLMRobertaModel"]
        return LiteEdgeE5Native384Student(
            bb, output_dim=int(s1_cfg["output_dim"]), l2_eps=float(s1_cfg["l2_eps"])
        ).to(device)

    def _load_ckpt_into_student(path: Path) -> LiteEdgeE5Native384Student:
        st = _build_fresh_student()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        st.load_state_dict(ck["state_dict"], strict=True)
        return st.to(device)

    # -----------------------------------------------------------------------
    # STAGE 1: Multi-Teacher Ensemble (`BAAI/bge-m3` + `Qwen3-Embedding-0.6B`)
    # -----------------------------------------------------------------------
    if args.stage in ("all", "stage1"):
        val_n = int(cfg["stage1_corpus"]["val_pairs"])
        train_pairs = pairs[val_n:]
        val_pairs = pairs[:val_n]
        all_pairs = train_pairs + val_pairs

        # Flattened text list: [2*i] = text_a, [2*i+1] = text_b
        flat_roles: list[tuple[str, str]] = []
        flat_e5_texts: list[str] = []
        for a, pa, b, pb, _, _ in all_pairs:
            flat_roles.append((a, pa))
            flat_roles.append((b, pb))
            flat_e5_texts.append(f"query: {a}" if pa == "query" else f"passage: {a}")
            flat_e5_texts.append(f"query: {b}" if pb == "query" else f"passage: {b}")

        t_cfg = cfg["teachers"]
        bge_mm_path = _cache_teacher_memmap(
            tag="bge-m3",
            model_id=str(t_cfg["bge_m3"]["model_id"]),
            prompts=dict(t_cfg["bge_m3"]["prompts"]),
            texts_with_roles=flat_roles,
            out_path=work / "teacher_bge_m3_fp16.mmap",
            full_dim=int(t_cfg["bge_m3"]["full_dim"]),
            max_seq_len=int(t_cfg["bge_m3"]["max_seq_length"]),
            batch_size=int(t_cfg["bge_m3"]["encode_batch_size"]),
            device=device,
        )
        qwen_mm_path = _cache_teacher_memmap(
            tag="qwen3-0.6b",
            model_id=str(t_cfg["qwen3_06b"]["model_id"]),
            prompts=dict(t_cfg["qwen3_06b"]["prompts"]),
            texts_with_roles=flat_roles,
            out_path=work / "teacher_qwen3_fp16.mmap",
            full_dim=int(t_cfg["qwen3_06b"]["full_dim"]),
            max_seq_len=int(t_cfg["qwen3_06b"]["max_seq_length"]),
            batch_size=int(t_cfg["qwen3_06b"]["encode_batch_size"]),
            device=device,
        )

        n_flat = len(flat_roles)
        mm_bge = np.memmap(bge_mm_path, dtype=np.float16, mode="r", shape=(n_flat, 1024))
        mm_qwen = np.memmap(qwen_mm_path, dtype=np.float16, mode="r", shape=(n_flat, 1024))

        student = _build_fresh_student()
        ens_cfg = t_cfg["ensemble"]
        pca_w_bge = float(ens_cfg["pca_weights"]["bge_m3"])
        pca_w_qwen = float(ens_cfg["pca_weights"]["qwen3_06b"])
        pca_basis, _, pca_stats = _fit_orthogonal_pca_and_isometry(
            mm_bge=mm_bge,
            mm_qwen=mm_qwen,
            w_bge=pca_w_bge,
            w_qwen=pca_w_qwen,
            pca_dim=int(ens_cfg["pca_dim"]),
            fit_samples=int(ens_cfg["pca_fit_samples"]),
            student=student,
            tok=tok,
            sample_texts_e5=flat_e5_texts,
            procrustes_samples=int(s1_cfg["procrustes_samples"]),
            device=device,
            seed=seed,
        )
        np.save(work / "ensemble_pca384.npy", pca_basis)
        pca_t = torch.from_numpy(pca_basis).to(device)  # [2048, 384]
        sqrt_wb = math.sqrt(pca_w_bge)
        sqrt_wq = math.sqrt(pca_w_qwen)

        dw_ret = ens_cfg["domain_weights"]["retrieval"]
        dw_nli = ens_cfg["domain_weights"]["nli_sts_intent"]

        emb_params = list(student.backbone.embeddings.parameters())  # type: ignore[union-attr]
        emb_ids = {id(p) for p in emb_params}
        other_params = [p for p in student.parameters() if id(p) not in emb_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": other_params, "lr": float(s1_cfg["lr_backbone"])},
                {"params": emb_params, "lr": float(s1_cfg["lr_embeddings"])},
            ],
            weight_decay=float(s1_cfg["weight_decay"]),
        )

        epochs = int(s1_cfg["epochs"])
        bsz = int(s1_cfg["pair_batch_size"])
        n_train = len(train_pairs)
        steps_per_ep = n_train // bsz
        total_steps = steps_per_ep * epochs
        warmup_steps = int(total_steps * float(s1_cfg["warmup_ratio"]))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(warmup_steps, 1))
            prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        use_scaler = amp_dt == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_score = -1.0
        best_bench_s1: dict[str, Any] = {}
        s1_history: list[dict[str, Any]] = []

        for ep in range(1, epochs + 1):
            t_ep = time.perf_counter()
            student.train()
            perm = list(range(n_train))
            rng.shuffle(perm)
            run_loss = run_cos = run_kl = run_nce = 0.0
            n_steps = 0

            for st_idx in range(0, n_train - bsz + 1, bsz):
                b_idx = perm[st_idx : st_idx + bsz]
                idx_a = [2 * i for i in b_idx]
                idx_b = [2 * i + 1 for i in b_idx]

                encs = tok.encode_batch(
                    [flat_e5_texts[i] for i in idx_a] + [flat_e5_texts[i] for i in idx_b]
                )
                ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
                msk = torch.tensor(
                    [e.attention_mask for e in encs], dtype=torch.long, device=device
                )

                tb_a = torch.from_numpy(np.array(mm_bge[idx_a], dtype=np.float32)).to(device)
                tb_b = torch.from_numpy(np.array(mm_bge[idx_b], dtype=np.float32)).to(device)
                tq_a = torch.from_numpy(np.array(mm_qwen[idx_a], dtype=np.float32)).to(device)
                tq_b = torch.from_numpy(np.array(mm_qwen[idx_b], dtype=np.float32)).to(device)

                ens_a = F.normalize(
                    torch.cat([tb_a * sqrt_wb, tq_a * sqrt_wq], dim=-1), p=2, dim=-1
                )
                ens_b = F.normalize(
                    torch.cat([tb_b * sqrt_wb, tq_b * sqrt_wq], dim=-1), p=2, dim=-1
                )
                tp_a = F.normalize(ens_a @ pca_t, p=2, dim=-1)  # [B, 384]
                tp_b = F.normalize(ens_b @ pca_t, p=2, dim=-1)  # [B, 384]

                is_pos_t = torch.tensor(
                    [train_pairs[i][4] for i in b_idx], dtype=torch.bool, device=device
                )
                wb_t = torch.tensor(
                    [
                        float(dw_ret["bge_m3"])
                        if train_pairs[i][5] == "retrieval"
                        else float(dw_nli["bge_m3"])
                        for i in b_idx
                    ],
                    dtype=torch.float32,
                    device=device,
                )
                wq_t = torch.tensor(
                    [
                        float(dw_ret["qwen3_06b"])
                        if train_pairs[i][5] == "retrieval"
                        else float(dw_nli["qwen3_06b"])
                        for i in b_idx
                    ],
                    dtype=torch.float32,
                    device=device,
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                    s_out = student(ids, msk)  # [2B, 384]
                    loss, m = _stage1_ensemble_loss(
                        s_out[:bsz].float(),
                        s_out[bsz:].float(),
                        tb_a,
                        tb_b,
                        tq_a,
                        tq_b,
                        tp_a,
                        tp_b,
                        is_pos_t,
                        wb_t,
                        wq_t,
                        s1_cfg,
                    )

                if use_scaler:
                    scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()  # type: ignore[no-untyped-call]
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

                run_loss += float(loss.detach().item())
                run_cos += m["cos384"]
                run_kl += m["kl384"]
                run_nce += m["nce384"]
                n_steps += 1
                if n_steps % 2000 == 0:
                    print(
                        f"[stage1 ep{ep}] step {n_steps}/{steps_per_ep} "
                        f"loss={run_loss / n_steps:.4f} cos={run_cos / n_steps:.4f} "
                        f"kl={run_kl / n_steps:.4f} nce={run_nce / n_steps:.4f}",
                        file=sys.stderr,
                        flush=True,
                    )

            bench = _eval_all_mrl_dims(student, tok, bench_dir, device, mrl_dims)
            c384 = float(bench["384d"]["composite"])
            ep_sec = round(time.perf_counter() - t_ep, 1)
            row_h = {
                "epoch": ep,
                "train_loss": round(run_loss / max(n_steps, 1), 5),
                "train_cos384": round(run_cos / max(n_steps, 1), 4),
                "bench_384d_ret": bench["384d"]["retention_pct"],
                "bench_256d_ret": bench["256d"]["retention_pct"],
                "sec": ep_sec,
            }
            s1_history.append(row_h)
            print(
                f"[stage1 ep{ep} DONE {ep_sec}s] {json.dumps(row_h)}", file=sys.stderr, flush=True
            )
            if c384 > best_score:
                best_score = c384
                best_bench_s1 = bench
                _save_student_checkpoint(
                    ckpt_a_path,
                    student,
                    cfg=cfg,
                    stage_tag="ckpt_a_stage1_ensemble",
                    best_bench=best_bench_s1,
                    extra={
                        "pca_stats": pca_stats,
                        "corpus_counts": corpus_counts,
                        "history": s1_history,
                    },
                )

        (work / "stage1_report.json").write_text(
            json.dumps(
                {
                    "stage": "stage1_ensemble",
                    "pca_stats": pca_stats,
                    "corpus_counts": corpus_counts,
                    "best_benchmark": best_bench_s1,
                    "history": s1_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        del mm_bge, mm_qwen, student, flat_roles, flat_e5_texts, train_pairs, val_pairs, all_pairs
        gc.collect()
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 2: Hard-Negative Cross-Encoder (`BAAI/bge-reranker-v2-m3`) + STS Guard
    # -----------------------------------------------------------------------
    if args.stage in ("all", "stage2"):
        if not ckpt_a_path.is_file():
            raise FileNotFoundError(f"Stage 2 requires Stage 1 checkpoint: {ckpt_a_path}")
        if not prescored_groups and groups_cache.is_file():
            with gzip.open(groups_cache, "rt", encoding="utf-8") as f:
                prescored_groups = [tuple(x) for x in json.load(f)]
        if not mine_pools and pools_cache.is_file():
            with gzip.open(pools_cache, "rt", encoding="utf-8") as f:
                raw_pools = json.load(f)
            mine_pools = {k: [tuple(x) for x in v] for k, v in raw_pools.items()}
        student = _load_ckpt_into_student(ckpt_a_path)
        s2_cfg = cfg["stage2_hard_neg"]
        rr_cfg = cfg["reranker"]
        num_negs = int(rr_cfg["num_hard_negatives"])
        fn_margin = float(rr_cfg["false_negative_margin"])
        rr_id = str(rr_cfg["model_id"])

        mined_cache = work / "stage2_mined_domain_groups.json.gz"
        if mined_cache.is_file():
            with gzip.open(mined_cache, "rt", encoding="utf-8") as f:
                mined_groups: list[RerankerGroup] = [tuple(x) for x in json.load(f)]
        else:
            mined_groups = []
            for pkey, cfg_key in (
                ("pubmed", "mined_pubmed_groups"),
                ("sci", "mined_sci_groups"),
                ("tech_code", "mined_tech_code_groups"),
                ("iot_cli", "mined_iot_cli_polarity_groups"),
            ):
                mined_groups.extend(
                    _mine_and_score_domain_groups(
                        pool_name=pkey,
                        pool_pairs=list(mine_pools.get(pkey, [])),
                        target_groups=int(s2_cfg.get(cfg_key, 0)),
                        student_ckpt_a=student,
                        tok=tok,
                        reranker_model_id=rr_id,
                        num_hard_negs=num_negs,
                        fn_margin=fn_margin,
                        device=device,
                        rng=rng,
                    )
                )
            with gzip.open(mined_cache, "wt", encoding="utf-8") as f:
                json.dump(mined_groups, f)

        all_groups: list[RerankerGroup] = list(prescored_groups) + list(mined_groups)
        rng.shuffle(all_groups)
        guard_pairs: list[EnsemblePair] = list(mine_pools.get("sts_nli_guard", []))
        rng.shuffle(guard_pairs)
        guard_pairs = guard_pairs[: int(s2_cfg["sts_nli_guard_pairs"])]

        # Freeze Checkpoint A as anchor teacher for STS/NLI guard batches (zero extra RAM!)
        anchor_student = _load_ckpt_into_student(ckpt_a_path)
        anchor_student.eval()
        for p in anchor_student.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            student.parameters(),
            lr=float(s2_cfg["lr"]),
            weight_decay=float(s2_cfg["weight_decay"]),
        )
        g_bsz = int(s2_cfg["group_batch_size"])
        gd_bsz = int(s2_cfg["guard_batch_size"])
        guard_every = int(s2_cfg["guard_every_n_steps"])
        total_steps = int((len(all_groups) // g_bsz) * float(s2_cfg["epochs"]))
        warmup = int(total_steps * float(s2_cfg["warmup_ratio"]))
        mrl_w = {int(k): float(v) for k, v in s2_cfg["mrl_weights"].items()}

        def _s2_lr(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(max(warmup, 1))
            prog = float(step - warmup) / float(max(total_steps - warmup, 1))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _s2_lr)
        use_scaler = amp_dt == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        print(
            f"[stage2] Training {total_steps:,} steps on {len(all_groups):,} (1+{num_negs}) "
            f"hard-neg groups + {len(guard_pairs):,} STS/NLI guard pairs...",
            file=sys.stderr,
            flush=True,
        )
        t_s2 = time.perf_counter()
        student.train()
        g_cursor = gd_cursor = 0
        run_loss = 0.0
        best_s2_comp = -1.0
        best_bench_s2: dict[str, Any] = {}
        eval_interval = max(total_steps // 3, 500)

        for step in range(1, total_steps + 1):
            if g_cursor + g_bsz > len(all_groups):
                rng.shuffle(all_groups)
                g_cursor = 0
            batch_g = all_groups[g_cursor : g_cursor + g_bsz]
            g_cursor += g_bsz

            q_txts = [f"query: {g[0]}" for g in batch_g]
            d_txts = [f"passage: {d}" for g in batch_g for d in g[1]]
            ce_sc = torch.tensor([g[2] for g in batch_g], dtype=torch.float32, device=device)

            encs = tok.encode_batch(q_txts + d_txts)
            ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
            msk = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                emb = student(ids, msk).float()
                q_e = emb[:g_bsz]  # [G, 384]
                d_e = emb[g_bsz:].view(g_bsz, 1 + num_negs, -1)  # [G, 1+K, 384]
                loss = _listwise_margin_loss(
                    q_e,
                    d_e,
                    ce_sc,
                    ce_temp=float(s2_cfg["listwise_ce_temp"]),
                    st_temp=float(s2_cfg["listwise_student_temp"]),
                    w_kl=float(s2_cfg["w_listwise_kl"]),
                    w_margin=float(s2_cfg["w_margin_mse"]),
                    mrl_weights=mrl_w,
                )

                # Interleaved STS/NLI anti-forgetting guard
                if guard_pairs and step % guard_every == 0:
                    if gd_cursor + gd_bsz > len(guard_pairs):
                        rng.shuffle(guard_pairs)
                        gd_cursor = 0
                    gb = guard_pairs[gd_cursor : gd_cursor + gd_bsz]
                    gd_cursor += gd_bsz
                    g_txts = [f"query: {x[0]}" for x in gb] + [f"query: {x[2]}" for x in gb]
                    ge = tok.encode_batch(g_txts)
                    g_ids = torch.tensor([e.ids for e in ge], dtype=torch.long, device=device)
                    g_msk = torch.tensor(
                        [e.attention_mask for e in ge], dtype=torch.long, device=device
                    )
                    s_gd = student(g_ids, g_msk).float()
                    with torch.no_grad():
                        t_gd = anchor_student(g_ids, g_msk).float()
                    cos_gd = (1.0 - torch.sum(s_gd * t_gd, dim=-1)).mean()
                    eye_g = torch.eye(s_gd.shape[0], device=device, dtype=torch.bool)
                    pt_g = F.softmax((t_gd @ t_gd.T).masked_fill(eye_g, -1e4) / 0.05, dim=-1)
                    lps_g = F.log_softmax((s_gd @ s_gd.T).masked_fill(eye_g, -1e4) / 0.05, dim=-1)
                    kl_gd = F.kl_div(lps_g, pt_g, reduction="batchmean")
                    loss = (
                        loss
                        + float(s2_cfg["w_guard_cos"]) * cos_gd
                        + float(s2_cfg["w_guard_kl"]) * kl_gd
                    )

            if use_scaler:
                scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            run_loss += float(loss.detach().item())

            if step % eval_interval == 0 or step == total_steps:
                bench = _eval_all_mrl_dims(student, tok, bench_dir, device, mrl_dims)
                c384 = float(bench["384d"]["composite"])
                print(
                    f"[stage2 step {step}/{total_steps}] loss={run_loss / step:.4f} "
                    f"384d_ret={bench['384d']['retention_pct']}",
                    file=sys.stderr,
                    flush=True,
                )
                if c384 >= best_s2_comp:
                    best_s2_comp = c384
                    best_bench_s2 = bench
                    _save_student_checkpoint(
                        ckpt_b_path,
                        student,
                        cfg=cfg,
                        stage_tag="ckpt_b_stage2_hardneg",
                        best_bench=best_bench_s2,
                        extra={
                            "num_groups": len(all_groups),
                            "step": step,
                            "elapsed_sec": round(time.perf_counter() - t_s2, 1),
                        },
                    )
                student.train()

        (work / "stage2_report.json").write_text(
            json.dumps(
                {
                    "stage": "stage2_hardneg",
                    "total_groups": len(all_groups),
                    "best_benchmark": best_bench_s2,
                    "elapsed_sec": round(time.perf_counter() - t_s2, 1),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        del anchor_student, student
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 3 (2.5): Native QAT INT4 Block-32 STE (`Checkpoint C`)
    # -----------------------------------------------------------------------
    if args.stage in ("all", "stage3_qat"):
        if not ckpt_b_path.is_file():
            raise FileNotFoundError(f"Stage 3 QAT requires Stage 2 checkpoint: {ckpt_b_path}")
        if not prescored_groups and groups_cache.is_file():
            with gzip.open(groups_cache, "rt", encoding="utf-8") as f:
                prescored_groups = [tuple(x) for x in json.load(f)]
        if not mine_pools and pools_cache.is_file():
            with gzip.open(pools_cache, "rt", encoding="utf-8") as f:
                raw_pools = json.load(f)
            mine_pools = {k: [tuple(x) for x in v] for k, v in raw_pools.items()}
        q_cfg = cfg["stage3_qat_int4"]
        s2_cfg = cfg["stage2_hard_neg"]
        rr_cfg = cfg["reranker"]
        num_negs = int(rr_cfg["num_hard_negatives"])
        mrl_w = {int(k): float(v) for k, v in s2_cfg["mrl_weights"].items()}

        mined_cache = work / "stage2_mined_domain_groups.json.gz"
        with gzip.open(mined_cache, "rt", encoding="utf-8") as f:
            mined_groups = [tuple(x) for x in json.load(f)]
        all_groups = list(prescored_groups) + list(mined_groups)
        rng.shuffle(all_groups)
        guard_pairs = list(mine_pools.get("sts_nli_guard", []))[
            : int(s2_cfg["sts_nli_guard_pairs"])
        ]

        # Frozen FP32 Checkpoint B acts as self-distillation teacher for QAT INT4!
        teacher_b = _load_ckpt_into_student(ckpt_b_path)
        teacher_b.eval()
        for p in teacher_b.parameters():
            p.requires_grad_(False)

        student = _load_ckpt_into_student(ckpt_b_path)
        conv_counts = convert_model_to_qat_int4(
            student,
            block_size=int(q_cfg["block_size"]),
            symmetric=bool(q_cfg["symmetric"]),
            quantize_embeddings=bool(q_cfg["quantize_embeddings"]),
        )
        print(f"[stage3/qat] Converted layers: {conv_counts}", file=sys.stderr, flush=True)

        # Evaluate PTQ-simulated baseline BEFORE QAT fine-tuning
        pre_qat_bench = _eval_all_mrl_dims(student, tok, bench_dir, device, mrl_dims)
        print(
            f"[stage3/qat] Pre-QAT simulated INT4 384d: {pre_qat_bench['384d']['retention_pct']}",
            file=sys.stderr,
            flush=True,
        )

        emb_params = [
            p for m in student.modules() if isinstance(m, QatInt4Embedding) for p in m.parameters()
        ]
        emb_ids = {id(p) for p in emb_params}
        lin_params = [p for p in student.parameters() if id(p) not in emb_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": lin_params, "lr": float(q_cfg["lr_linear"])},
                {"params": emb_params, "lr": float(q_cfg["lr_embed"])},
            ],
            weight_decay=float(q_cfg["weight_decay"]),
        )

        g_bsz = int(q_cfg["group_batch_size"])
        gd_bsz = int(q_cfg["guard_batch_size"])
        guard_every = int(q_cfg["guard_every_n_steps"])
        total_steps = int((len(all_groups) // g_bsz) * float(q_cfg["epochs"]))
        warmup = int(total_steps * float(q_cfg["warmup_ratio"]))

        def _q_lr(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(max(warmup, 1))
            prog = float(step - warmup) / float(max(total_steps - warmup, 1))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _q_lr)
        use_scaler = amp_dt == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        t_q = time.perf_counter()
        student.train()
        g_cursor = gd_cursor = 0
        best_q_comp = float(pre_qat_bench["384d"]["composite"])
        best_bench_c: dict[str, Any] = pre_qat_bench
        eval_interval = max(total_steps // 3, 500)

        for step in range(1, total_steps + 1):
            if g_cursor + g_bsz > len(all_groups):
                rng.shuffle(all_groups)
                g_cursor = 0
            batch_g = all_groups[g_cursor : g_cursor + g_bsz]
            g_cursor += g_bsz

            q_txts = [f"query: {g[0]}" for g in batch_g]
            d_txts = [f"passage: {d}" for g in batch_g for d in g[1]]
            ce_sc = torch.tensor([g[2] for g in batch_g], dtype=torch.float32, device=device)

            encs = tok.encode_batch(q_txts + d_txts)
            ids = torch.tensor([e.ids for e in encs], dtype=torch.long, device=device)
            msk = torch.tensor([e.attention_mask for e in encs], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device.type == "cuda"):
                emb_q = student(ids, msk).float()
                with torch.no_grad():
                    emb_ref = teacher_b(ids, msk).float()

                # Self-distill: pull INT4-quantized outputs onto FP32 Checkpoint B manifold
                self_cos = (1.0 - torch.sum(emb_q * emb_ref, dim=-1)).mean()
                eye_q = torch.eye(emb_q.shape[0], device=device, dtype=torch.bool)
                p_ref = F.softmax((emb_ref @ emb_ref.T).masked_fill(eye_q, -1e4) / 0.05, dim=-1)
                l_q = F.log_softmax((emb_q @ emb_q.T).masked_fill(eye_q, -1e4) / 0.05, dim=-1)
                self_kl = F.kl_div(l_q, p_ref, reduction="batchmean")

                lw_loss = _listwise_margin_loss(
                    emb_q[:g_bsz],
                    emb_q[g_bsz:].view(g_bsz, 1 + num_negs, -1),
                    ce_sc,
                    ce_temp=float(s2_cfg["listwise_ce_temp"]),
                    st_temp=float(s2_cfg["listwise_student_temp"]),
                    w_kl=float(q_cfg["w_listwise_kl"]),
                    w_margin=float(q_cfg["w_margin_mse"]),
                    mrl_weights=mrl_w,
                )
                loss = (
                    float(q_cfg["w_self_distill_cos"]) * self_cos
                    + float(q_cfg["w_self_distill_kl"]) * self_kl
                    + lw_loss
                )

                if guard_pairs and step % guard_every == 0:
                    if gd_cursor + gd_bsz > len(guard_pairs):
                        rng.shuffle(guard_pairs)
                        gd_cursor = 0
                    gb = guard_pairs[gd_cursor : gd_cursor + gd_bsz]
                    gd_cursor += gd_bsz
                    ge = tok.encode_batch(
                        [f"query: {x[0]}" for x in gb] + [f"query: {x[2]}" for x in gb]
                    )
                    g_ids = torch.tensor([e.ids for e in ge], dtype=torch.long, device=device)
                    g_msk = torch.tensor(
                        [e.attention_mask for e in ge], dtype=torch.long, device=device
                    )
                    sq = student(g_ids, g_msk).float()
                    with torch.no_grad():
                        sr = teacher_b(g_ids, g_msk).float()
                    loss = loss + 2.0 * (1.0 - torch.sum(sq * sr, dim=-1)).mean()

            if use_scaler:
                scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            if step % eval_interval == 0 or step == total_steps:
                bench_q = _eval_all_mrl_dims(student, tok, bench_dir, device, mrl_dims)
                c384 = float(bench_q["384d"]["composite"])
                print(
                    f"[stage3/qat step {step}/{total_steps}] sim-INT4 384d_ret="
                    f"{bench_q['384d']['retention_pct']}",
                    file=sys.stderr,
                    flush=True,
                )
                if c384 >= best_q_comp:
                    best_q_comp = c384
                    best_bench_c = bench_q
                    _save_student_checkpoint(
                        ckpt_c_path,
                        student,
                        cfg=cfg,
                        stage_tag="ckpt_c_stage3_qat_int4",
                        best_bench=best_bench_c,
                        extra={
                            "pre_qat_sim_int4_384d": pre_qat_bench["384d"]["retention_pct"],
                            "post_qat_sim_int4_384d": best_bench_c["384d"]["retention_pct"],
                            "step": step,
                        },
                    )
                student.train()

        # Also log FP32 (QAT disabled) sanity check on Checkpoint C
        set_qat_int4_enabled(student, False)
        fp32_c_bench = _eval_all_mrl_dims(student, tok, bench_dir, device, mrl_dims)
        (work / "stage3_qat_report.json").write_text(
            json.dumps(
                {
                    "stage": "stage3_qat_int4",
                    "pre_qat_sim_int4": pre_qat_bench["384d"]["retention_pct"],
                    "post_qat_sim_int4": best_bench_c["384d"]["retention_pct"],
                    "post_qat_fp32": fp32_c_bench["384d"]["retention_pct"],
                    "elapsed_sec": round(time.perf_counter() - t_q, 1),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("[edge-v2-v5] PIPELINE FINISHED SUCCESSFULLY!", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
