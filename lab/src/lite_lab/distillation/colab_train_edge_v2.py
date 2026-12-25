#!/usr/bin/env python3
"""Colab GPU Tier 2 Edge v2 (`v0.3.0`, 100% MIT): BAAI/bge-m3 -> 16.4k Unigram + 256d MRL.

Addresses every empirical gap diagnosed in the v0.2.0 external public MTEB v2 benchmark:
  1. Permissive MIT License: Replaces `google/embeddinggemma-300m` (Gemma Terms) with
     `BAAI/bge-m3` (MIT, 1024d) + `intfloat/multilingual-e5-small` (MIT, 12 intact layers).
  2. Biomedical / Scientific / Long-Passage Retrieval:
     - Expands Unigram vocabulary `10,240 -> 16,384` (~0.95 MiB) with biomedical/scientific
       and Portuguese retrieval lexicon to eliminate rare-term fragmentation on NFCorpus/SciFact.
     - Scales native MRL head `128d -> 256d` (`[64, 128, 256]`, +0.05 MiB in INT4).
     - Streams `1.2M` zero-contamination pairs (`mMARCO-PT`, `MS MARCO EN`, `PubMed`/`SciQ`/
       `SPECTER`, `WikiMatrix`, `TED`, `XNLI-PT`, `PAWS-X PT`, `StackExchange`, `CodeSearchNet`,
       `Natural Questions`, `Wikipedia PT/EN`, disjoint IoT/CLI polarity; `Tatoeba` EXCLUDED).
  3. Full-1024d Relational Geometry + Ordered PCA-256 Matryoshka + Masked InfoNCE:
     - Computes Teacher `B x B` similarity matrix in FULL `1024d` for `KL-Ranking` & `Rel-MSE`.
     - Fits orthogonal PCA basis `U_256` (`[1024, 256]`) on 50k Teacher vectors so `256d`/`128d`/
       `64d` naturally inherit optimal Matryoshka ordering via closed-form Ridge Procrustes init.
     - Applies symmetric `InfoNCE (tau=0.04)` strictly to true positive retrieval pairs
       (`is_pos == 1`), while contradictions (`is_pos == 0`) use Teacher KL/MSE only.
"""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F  # noqa: N812
import yaml
from numpy.typing import NDArray
from tokenizers import Tokenizer
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colab_train_t2b_v2 import (
    prune_e5_unigram_tokenizer,
    ridge_procrustes_init_proj,
)
from colab_train_t2b_v3 import _build_combinatorial_polarity_pairs
from colab_train_tier2 import (
    LiteEdgeE5Student,
    collect_forbidden_benchmark_texts,
    evaluate_model_benchmarks,
    l2_norm_np,
    set_seed,
)

# Tuple: (text_a, prompt_a, text_b, prompt_b, is_positive_for_infonce)
CorpusPair = tuple[str, str, str, str, bool]


def _stream_edge_v2_corpus(
    cfg: dict[str, Any],
    forbidden: set[str],
    rng: random.Random,
) -> tuple[list[CorpusPair], list[str], dict[str, int]]:
    """Stream ~1.2M zero-contamination bilingual + retrieval + biomedical/scientific pairs."""
    from datasets import load_dataset

    caps: dict[str, int] = dict(cfg["corpus"]["caps"])
    target_total = int(cfg["corpus"]["target_total_pairs"])
    pairs: list[CorpusPair] = []
    vocab_boost_texts: list[str] = []
    counts: dict[str, int] = {}

    def _valid(a: str, b: str) -> bool:
        ac, bc = a.strip(), b.strip()
        if not (8 <= len(ac) <= 1200 and 8 <= len(bc) <= 1200):
            return False
        return ac.lower() not in forbidden and bc.lower() not in forbidden

    def _commit(
        name: str,
        buf: list[CorpusPair],
        limit: int,
        *,
        boost_vocab_sample: int = 0,
    ) -> None:
        rng.shuffle(buf)
        kept = buf[:limit]
        pairs.extend(kept)
        counts[name] = len(kept)
        if boost_vocab_sample > 0:
            for item in kept[:boost_vocab_sample]:
                vocab_boost_texts.append(item[0])
                vocab_boost_texts.append(item[2])
        print(
            f"[edge-v2/corpus] {name}: +{len(kept):,} pairs (running total={len(pairs):,})",
            file=sys.stderr,
            flush=True,
        )

    # 1. mMARCO Portuguese (real PT-BR web search query -> positive passage retrieval!)
    try:
        lim = int(caps.get("mmarco_pt", 220000))
        buf: list[CorpusPair] = []
        for repo_id, subset_name in (
            ("unicamp-dl/mmarco", "portuguese"),
            ("sentence-transformers/mMARCO", "portuguese"),
        ):
            if len(buf) >= lim:
                break
            try:
                ds = load_dataset(repo_id, subset_name, split="train", streaming=True)
                for row in ds:
                    if len(buf) >= lim:
                        break
                    q = str(row.get("query", "")).strip()[:300]
                    p = str(row.get("positive", "")).strip()[:900]
                    if _valid(q, p):
                        buf.append((q, "query", p, "document", True))
                if buf:
                    break
            except Exception as inner_exc:
                print(
                    f"[edge-v2/corpus] note {repo_id} skipped: {inner_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        _commit("mmarco_pt", buf, lim, boost_vocab_sample=12000)
    except Exception as exc:
        print(f"[edge-v2/corpus] WARNING mmarco_pt failed: {exc}", file=sys.stderr, flush=True)

    # 2. MS MARCO English (query -> positive passage retrieval)
    try:
        lim = int(caps.get("msmarco_en", 140000))
        buf = []
        for repo_id, cfg_name in (
            ("sentence-transformers/msmarco-bm25", "triplet-hard"),
            ("sentence-transformers/msmarco", "bm25"),
            ("sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1", "triplet"),
        ):
            if len(buf) >= lim:
                break
            try:
                ds = load_dataset(repo_id, cfg_name, split="train", streaming=True)
                for row in ds:
                    if len(buf) >= lim:
                        break
                    q = str(row.get("query", "")).strip()[:300]
                    p = str(row.get("positive", row.get("passage", ""))).strip()[:900]
                    if _valid(q, p):
                        buf.append((q, "query", p, "document", True))
                if buf:
                    break
            except Exception as inner_exc:
                print(
                    f"[edge-v2/corpus] note {repo_id} skipped: {inner_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        _commit("msmarco_en", buf, lim, boost_vocab_sample=6000)
    except Exception as exc:
        print(f"[edge-v2/corpus] WARNING msmarco_en failed: {exc}", file=sys.stderr, flush=True)

    # 3. Biomedical / PubMed Retrieval (directly targets rare biomedical vocabulary & NFCorpus!)
    try:
        lim = int(caps.get("pubmed_biomed", 120000))
        buf = []
        biomed_specs: tuple[tuple[str, str | None, str, str, str], ...] = (
            ("qiaojin/PubMedQA", "pqa_artificial", "train", "question", "context"),
            ("sentence-transformers/pubmed-title-abs", None, "train", "title", "abstract"),
            ("armanc/scientific_papers", "pubmed", "train", "abstract", "article"),
            ("ccdv/pubmed-summarization", "document", "train", "abstract", "article"),
        )
        for repo_id, cfg_opt, split_name, k1, k2 in biomed_specs:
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
                    raw_a = row.get(k1, "")
                    raw_b = row.get(k2, "")
                    if isinstance(raw_b, dict) and "contexts" in raw_b:
                        raw_b = " ".join(str(x) for x in raw_b["contexts"])
                    a = str(raw_a).strip()[:350]
                    b = str(raw_b).strip()[:900]
                    if _valid(a, b):
                        buf.append((a, "query", b, "document", True))
            except Exception as inner_exc:
                print(
                    f"[edge-v2/corpus] note biomed {repo_id} skipped: {inner_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        _commit("pubmed_biomed", buf, lim, boost_vocab_sample=18000)
    except Exception as exc:
        print(f"[edge-v2/corpus] WARNING pubmed_biomed failed: {exc}", file=sys.stderr, flush=True)

    # 4. Scientific Papers / SPECTER / SciQ (targets SciFact & scientific terminology!)
    try:
        lim = int(caps.get("specter_sciq_sci", 100000))
        buf = []
        sci_specs: tuple[tuple[str, str | None, str, str, str], ...] = (
            ("sentence-transformers/specter", "pair", "train", "anchor", "positive"),
            ("sentence-transformers/s2orc", "title-abstract-pair", "train", "title", "abstract"),
            ("allenai/sciq", None, "train", "question", "support"),
            ("sentence-transformers/agnews", None, "train", "title", "description"),
        )
        for repo_id, cfg_opt, split_name, k1, k2 in sci_specs:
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
                        buf.append((a, "query", b, "document", True))
            except Exception as inner_exc:
                print(
                    f"[edge-v2/corpus] note sci {repo_id} skipped: {inner_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        _commit("specter_sciq_sci", buf, lim, boost_vocab_sample=15000)
    except Exception as exc:
        print(
            f"[edge-v2/corpus] WARNING specter_sciq_sci failed: {exc}",
            file=sys.stderr,
            flush=True,
        )

    # 5. XNLI Portuguese (entailment=positive, contradiction=Teacher-calibrated negative)
    try:
        ds = load_dataset("facebook/xnli", "pt", split="train", streaming=True)
        ent_buf: list[CorpusPair] = []
        con_buf: list[CorpusPair] = []
        lim_ent = int(caps.get("xnli_pt_entailment", 120000))
        lim_con = int(caps.get("xnli_pt_contradiction_pairs", 35000))
        for row in ds:
            if len(ent_buf) >= lim_ent and len(con_buf) >= lim_con:
                break
            p = str(row["premise"]).strip()
            h = str(row["hypothesis"]).strip()
            lbl = int(row["label"])
            if not _valid(p, h):
                continue
            if lbl == 0 and len(ent_buf) < lim_ent:
                ent_buf.append((p, "STS", h, "STS", True))
            elif lbl == 2 and len(con_buf) < lim_con:
                con_buf.append((p, "STS", h, "STS", False))
        _commit("xnli_pt_entailment", ent_buf, lim_ent, boost_vocab_sample=4000)
        _commit("xnli_pt_contradiction", con_buf, lim_con)
    except Exception as exc:
        print(f"[edge-v2/corpus] WARNING xnli_pt failed: {exc}", file=sys.stderr, flush=True)

    # 6. PAWS-X Portuguese (adversarial paraphrases)
    try:
        lim = int(caps.get("paws_x_pt", 25000))
        ds = load_dataset("google-research-datasets/paws-x", "pt", split="train", streaming=True)
        buf = []
        for row in ds:
            if len(buf) >= lim:
                break
            s1 = str(row["sentence1"]).strip()
            s2 = str(row["sentence2"]).strip()
            is_pos = int(row.get("label", 1)) == 1
            if _valid(s1, s2):
                buf.append((s1, "STS", s2, "STS", is_pos))
        _commit("paws_x_pt", buf, lim)
    except Exception as exc:
        print(f"[edge-v2/corpus] WARNING paws_x_pt failed: {exc}", file=sys.stderr, flush=True)

    # 7. Cross-lingual PT<->EN without Tatoeba: WikiMatrix + TED Talks
    for repo_id, cfg_name, cap_key in (
        ("sentence-transformers/parallel-sentences-wikimatrix", "en-pt", "wikimatrix_en_pt"),
        ("sentence-transformers/parallel-sentences-talks", "en-pt", "talks_en_pt"),
    ):
        try:
            lim = int(caps.get(cap_key, 120000))
            ds = load_dataset(repo_id, cfg_name, split="train", streaming=True)
            buf = []
            for row in ds:
                if len(buf) >= lim:
                    break
                en = str(row.get("english", "")).strip()
                pt = str(row.get("non_english", "")).strip()
                if _valid(pt, en):
                    # Alternate PT->EN and EN->PT directions for symmetric cross-lingual retrieval
                    if len(buf) % 2 == 0:
                        buf.append((pt, "query", en, "document", True))
                    else:
                        buf.append((en, "query", pt, "document", True))
            _commit(cap_key, buf, lim, boost_vocab_sample=4000)
        except Exception as exc:
            print(f"[edge-v2/corpus] WARNING {cap_key} failed: {exc}", file=sys.stderr, flush=True)

    # 8. Natural Questions + All-NLI + StackExchange Tech + CodeSearchNet
    for repo_id, cfg_name, cap_key, k1, k2, p1, p2 in (
        (
            "sentence-transformers/natural-questions",
            "pair",
            "natural_questions",
            "query",
            "answer",
            "query",
            "document",
        ),
        (
            "sentence-transformers/all-nli",
            "pair",
            "all_nli_en",
            "anchor",
            "positive",
            "STS",
            "STS",
        ),
        (
            "sentence-transformers/stackexchange-duplicates",
            "title-title-pair",
            "stackexchange_tech",
            "title1",
            "title2",
            "query",
            "document",
        ),
        (
            "sentence-transformers/codesearchnet",
            "pair",
            "codesearchnet",
            "comment",
            "code",
            "query",
            "document",
        ),
    ):
        try:
            lim = int(caps.get(cap_key, 90000))
            ds = load_dataset(repo_id, cfg_name, split="train", streaming=True)
            buf = []
            for row in ds:
                if len(buf) >= lim:
                    break
                a = str(row.get(k1, "")).strip()[:350]
                b = str(row.get(k2, "")).strip()[:800]
                if _valid(a, b):
                    buf.append((a, p1, b, p2, True))
            _commit(cap_key, buf, lim, boost_vocab_sample=3000)
        except Exception as exc:
            print(f"[edge-v2/corpus] WARNING {cap_key} failed: {exc}", file=sys.stderr, flush=True)

    # 9. Wikipedia PT & EN dense RAG passages
    for lang_code, cap_key, tag in (
        ("20231101.pt", "wiki_pt", "wiki_pt"),
        ("20231101.en", "wiki_en", "wiki_en"),
    ):
        try:
            lim = int(caps.get(cap_key, 70000))
            ds = load_dataset("wikimedia/wikipedia", lang_code, split="train", streaming=True)
            buf = []
            for row in ds:
                if len(buf) >= lim:
                    break
                title = str(row.get("title", "")).strip()
                body = str(row.get("text", "")).strip()
                paras = [p.strip() for p in body.split("\n\n") if 80 <= len(p.strip()) <= 850]
                if not title or not paras:
                    continue
                passage = paras[0]
                first_sent = passage.split(".")[0].strip()
                q_text = f"{title}: {first_sent[:150]}" if first_sent else title
                if _valid(q_text, passage):
                    buf.append((q_text, "query", passage, "document", True))
            _commit(tag, buf, lim, boost_vocab_sample=4000)
        except Exception as exc:
            print(f"[edge-v2/corpus] WARNING {tag} failed: {exc}", file=sys.stderr, flush=True)

    # 10. Combinatorial disjoint IoT & CLI polarity pairs
    curated_raw: list[CorpusPair] = [
        (a, pa, b, pb, True)
        for a, pa, b, pb in _build_combinatorial_polarity_pairs()
        if _valid(a, b)
    ]
    for a, _, b, _, _ in curated_raw:
        vocab_boost_texts.append(a)
        vocab_boost_texts.append(b)
    upsample = int(caps.get("curated_polarity_upsample", 18))
    curated_all = curated_raw * upsample
    counts["curated_polarity_iot_cli"] = len(curated_all)
    print(
        f"[edge-v2/corpus] curated_polarity_iot_cli: {len(curated_raw)} unique x{upsample} "
        f"= +{len(curated_all):,} pairs",
        file=sys.stderr,
        flush=True,
    )

    rng.shuffle(pairs)
    general_cap = max(10000, target_total - len(curated_all))
    pairs = pairs[:general_cap] + curated_all
    rng.shuffle(pairs)
    return pairs, vocab_boost_texts, counts


def _encode_bge_m3_memmap(
    st_teacher: Any,
    pairs: list[CorpusPair],
    emb_a_path: Path,
    emb_b_path: Path,
    *,
    full_dim: int,
    batch_size: int,
    chunk_size: int,
) -> None:
    """Encode 2*N texts with BAAI/bge-m3 into FULL 1024d FP16 memmap files."""
    n = len(pairs)
    mm_a = np.memmap(emb_a_path, dtype=np.float16, mode="w+", shape=(n, full_dim))
    mm_b = np.memmap(emb_b_path, dtype=np.float16, mode="w+", shape=(n, full_dim))

    def _encode_list(texts: list[str]) -> NDArray[np.float16]:
        with torch.inference_mode():
            emb = st_teacher.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        arr = l2_norm_np(np.asarray(emb, dtype=np.float32)[:, :full_dim])
        out_f16: NDArray[np.float16] = arr.astype(np.float16)
        return out_f16

    t0 = time.perf_counter()
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sub = pairs[start:end]
        mm_a[start:end] = _encode_list([p[0] for p in sub])
        mm_b[start:end] = _encode_list([p[2] for p in sub])
        mm_a.flush()
        mm_b.flush()
        elapsed = time.perf_counter() - t0
        rate = (end * 2) / max(elapsed, 1e-6)
        eta = ((n - end) * 2) / max(rate, 1e-6)
        print(
            f"[edge-v2/teacher] Encoded {end:,}/{n:,} pairs ({end * 2:,} texts) | "
            f"{rate:.0f} texts/s | elapsed={elapsed:.0f}s | ETA={eta:.0f}s",
            file=sys.stderr,
            flush=True,
        )
    del mm_a, mm_b


def _fit_orthogonal_pca_basis(
    mm_a: np.memmap[Any, Any],
    mm_b: np.memmap[Any, Any],
    *,
    pca_dim: int,
    n_samples: int,
    seed: int,
) -> NDArray[np.float32]:
    """Fit top-`pca_dim` ordered principal components [full_dim, pca_dim] for natural MRL order."""
    rng_np = np.random.default_rng(seed)
    n_total = int(mm_a.shape[0])
    half = min(n_samples // 2, n_total)
    idxs = rng_np.choice(n_total, size=half, replace=False)
    mat = np.concatenate(
        [np.asarray(mm_a[idxs], dtype=np.float32), np.asarray(mm_b[idxs], dtype=np.float32)],
        axis=0,
    )  # [2*half, 1024]
    cov = (mat.T @ mat) / float(mat.shape[0])  # [1024, 1024]
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    basis: NDArray[np.float32] = eigvecs[:, order[:pca_dim]].astype(np.float32)  # [1024, 256]
    total_var = float(np.sum(np.maximum(eigvals, 0.0)))
    var_64 = float(np.sum(np.maximum(eigvals[:64], 0.0))) / max(total_var, 1e-12)
    var_128 = float(np.sum(np.maximum(eigvals[:128], 0.0))) / max(total_var, 1e-12)
    var_256 = float(np.sum(np.maximum(eigvals[:256], 0.0))) / max(total_var, 1e-12)
    print(
        f"[edge-v2/pca] BGE-M3 1024d explained energy: "
        f"64d={var_64 * 100:.1f}% | 128d={var_128 * 100:.1f}% | 256d={var_256 * 100:.1f}%",
        file=sys.stderr,
        flush=True,
    )
    return basis


def edge_v2_hybrid_loss(
    student_vecs: Tensor,
    teacher_full: Tensor,
    pca_basis: Tensor,
    pos_mask: Tensor,
    *,
    kl_temp: float,
    infonce_temp: float,
    w_cosine: float,
    w_kl_rank: float,
    w_infonce: float,
    w_rel_mse: float,
    w_mrl128: float,
    w_mrl64: float,
    l2_eps: float,
) -> tuple[Tensor, float, float, float]:
    """Combined Full-1024d KL-Ranking + Ordered PCA Cosine + Masked InfoNCE + MRL (64/128/256).

    Shapes:
      student_vecs: [2*B, 256]  (first B = query/a, second B = doc/b)
      teacher_full: [2*B, 1024] (full BGE-M3 L2-normalized vectors)
      pca_basis:    [1024, 256] (ordered orthogonal PCA basis)
      pos_mask:     [B]         (bool mask: True for positive retrieval pairs)
    """
    sv = student_vecs.float()
    tf = F.normalize(teacher_full.float(), p=2, dim=-1, eps=l2_eps)
    n2 = sv.shape[0]
    bsz = n2 // 2

    # 1. Full 1024d Teacher relational similarity matrix [2B, 2B]
    t_sim = tf @ tf.T
    s_sim = sv @ sv.T
    eye_mask = torch.eye(n2, device=sv.device, dtype=torch.bool)
    off_mask = ~eye_mask

    # 2. Ordered PCA-256 cosine alignment (induces natural Matryoshka ordering)
    t_pca256 = F.normalize(tf @ pca_basis, p=2, dim=-1, eps=l2_eps)
    cos_vals = torch.sum(sv * t_pca256, dim=-1)
    loss_cos = (1.0 - cos_vals).mean()

    # 3. Full-1024d KL-Ranking & Relational MSE
    t_logits = t_sim.masked_fill(eye_mask, -1e4) / kl_temp
    s_logits = s_sim.masked_fill(eye_mask, -1e4) / kl_temp
    loss_kl = F.kl_div(
        F.log_softmax(s_logits, dim=-1),
        F.softmax(t_logits, dim=-1),
        reduction="batchmean",
    )
    loss_rel = F.mse_loss(s_sim[off_mask], t_sim[off_mask])

    # 4. Symmetric Masked InfoNCE on true positive retrieval pairs (a_i <-> b_i)
    def _infonce(va: Tensor, vb: Tensor) -> Tensor:
        if not bool(pos_mask.any()):
            return va.new_tensor(0.0)
        sim_ab = (va @ vb.T) / infonce_temp  # [B, B]
        targets = torch.arange(bsz, device=va.device)
        l_ab = F.cross_entropy(sim_ab, targets, reduction="none")
        l_ba = F.cross_entropy(sim_ab.T, targets, reduction="none")
        pos_f = pos_mask.float()
        denom = torch.clamp(pos_f.sum(), min=1.0)
        return 0.5 * (((l_ab + l_ba) * pos_f).sum() / denom)

    loss_nce = _infonce(sv[:bsz], sv[bsz:])

    # 5. Multi-scale MRL supervision at 128d and 64d (Cosine vs PCA + KL vs full-1024d + InfoNCE)
    def _mrl_prefix_loss(k: int) -> Tensor:
        sk = F.normalize(sv[:, :k], p=2, dim=-1, eps=l2_eps)
        tk = F.normalize(t_pca256[:, :k], p=2, dim=-1, eps=l2_eps)
        l_c = (1.0 - torch.sum(sk * tk, dim=-1)).mean()
        sk_sim = sk @ sk.T
        l_k = F.kl_div(
            F.log_softmax(sk_sim.masked_fill(eye_mask, -1e4) / kl_temp, dim=-1),
            F.softmax(t_logits, dim=-1),
            reduction="batchmean",
        )
        l_n = _infonce(sk[:bsz], sk[bsz:])
        return 0.45 * l_c + 0.35 * l_k + 0.20 * l_n

    loss_mrl128 = _mrl_prefix_loss(128)
    loss_mrl64 = _mrl_prefix_loss(64)

    total = (
        w_cosine * loss_cos
        + w_kl_rank * loss_kl
        + w_infonce * loss_nce
        + w_rel_mse * loss_rel
        + w_mrl128 * loss_mrl128
        + w_mrl64 * loss_mrl64
    )
    return total, float(cos_vals.mean().item()), float(loss_kl.item()), float(loss_nce.item())


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab GPU lite-embed-edge-v2 (MIT, BGE-M3).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--bench-dir", required=True)
    parser.add_argument("--work-dir", default="/content/lite_edge_v2_work")
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    bench_dir = Path(args.bench_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"])
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    use_bf16 = torch.cuda.is_available() and (torch.cuda.get_device_capability(0)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    hf_token = os.environ.get("HF_TOKEN")
    forbidden = collect_forbidden_benchmark_texts(bench_dir)
    print(
        f"[edge-v2] Device={device} ({gpu_name}, amp={amp_dtype}) | seed={seed} | "
        f"zero-leakage={len(forbidden)}",
        file=sys.stderr,
        flush=True,
    )

    # 1. Stream or reuse 1.2M pair corpus
    pairs_file = work_dir / "pairs_edge_v2.jsonl"
    boost_file = work_dir / "vocab_boost_texts.json"
    meta_file = work_dir / "corpus_meta.json"
    if pairs_file.is_file() and meta_file.is_file() and boost_file.is_file():
        print(f"[edge-v2] Reusing cached corpus {pairs_file}", file=sys.stderr, flush=True)
        pairs: list[CorpusPair] = [
            (r["a"], r["pa"], r["b"], r["pb"], bool(r["pos"]))
            for r in (
                json.loads(line)
                for line in pairs_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        ]
        vocab_boost_texts: list[str] = json.loads(boost_file.read_text(encoding="utf-8"))
        source_counts: dict[str, int] = json.loads(meta_file.read_text(encoding="utf-8"))
    else:
        rng = random.Random(seed)
        pairs, vocab_boost_texts, source_counts = _stream_edge_v2_corpus(cfg, forbidden, rng)
        with pairs_file.open("w", encoding="utf-8") as fh:
            for a, pa, b, pb, is_pos in pairs:
                fh.write(
                    json.dumps(
                        {"a": a, "pa": pa, "b": b, "pb": pb, "pos": is_pos}, ensure_ascii=False
                    )
                    + "\n"
                )
        boost_file.write_text(json.dumps(vocab_boost_texts, ensure_ascii=False), encoding="utf-8")
        meta_file.write_text(json.dumps(source_counts, indent=2), encoding="utf-8")
    print(
        f"[edge-v2] Corpus ready: {len(pairs):,} pairs ({len(pairs) * 2:,} texts) | "
        f"sources={source_counts}",
        file=sys.stderr,
        flush=True,
    )

    # 2. Precompute FULL 1024d BAAI/bge-m3 Teacher memmap (FP16 native on T4/L4!)
    t_cfg = cfg["teacher"]
    full_dim = int(t_cfg["full_dim"])
    pca_dim = int(t_cfg["pca_dim"])
    emb_a_path = work_dir / "teacher_a_f16.mmap"
    emb_b_path = work_dir / "teacher_b_f16.mmap"
    done_flag = work_dir / "teacher_cache.done"
    if not done_flag.is_file():
        from sentence_transformers import SentenceTransformer

        print(f"[edge-v2] Loading MIT Teacher {t_cfg['model_id']}...", file=sys.stderr, flush=True)
        teacher_dtype = torch.bfloat16 if use_bf16 else torch.float16
        st_teacher = SentenceTransformer(
            str(t_cfg["model_id"]),
            device=str(device),
            token=hf_token,
            model_kwargs={"dtype": teacher_dtype},
        )
        st_teacher.max_seq_length = int(t_cfg["max_seq_length"])
        st_teacher.eval()
        _encode_bge_m3_memmap(
            st_teacher,
            pairs,
            emb_a_path,
            emb_b_path,
            full_dim=full_dim,
            batch_size=int(t_cfg["encode_batch_size"]),
            chunk_size=int(t_cfg["chunk_size"]),
        )
        done_flag.write_text("ok\n", encoding="utf-8")
        del st_teacher
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mm_a = np.memmap(emb_a_path, dtype=np.float16, mode="r", shape=(len(pairs), full_dim))
    mm_b = np.memmap(emb_b_path, dtype=np.float16, mode="r", shape=(len(pairs), full_dim))

    # Fit or load ordered PCA-256 basis
    pca_path = work_dir / "bge_m3_pca256.npy"
    if pca_path.is_file():
        pca_np = np.load(pca_path).astype(np.float32)
    else:
        pca_np = _fit_orthogonal_pca_basis(
            mm_a,
            mm_b,
            pca_dim=pca_dim,
            n_samples=int(t_cfg["pca_fit_samples"]),
            seed=seed,
        )
        np.save(pca_path, pca_np)
    pca_basis_gpu = torch.from_numpy(pca_np).to(device)  # [1024, 256]

    n_val = int(cfg["corpus"]["val_pairs"])
    val_indices = list(range(n_val))
    train_indices = list(range(n_val, len(pairs)))

    # 3. Prune E5-small Unigram vocabulary 250k -> 16,384 (including biomedical/scientific boost!)
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    s_cfg = cfg["student"]
    vocab_size = int(cfg["tokenizer"]["target_vocab_size"])
    e5_snap = Path(snapshot_download(str(s_cfg["base_model_id"]), token=hf_token))
    tok_dir = work_dir / "tokenizer_e5_16k"
    e5_prompts = {"query": "query: ", "document": "passage: ", "STS": "query: "}
    if not (tok_dir / "tokenizer.json").is_file():
        vocab_texts: list[str] = []
        step = max(1, len(pairs) // 160000)
        for i in range(0, len(pairs), step):
            vocab_texts.append(pairs[i][0])
            vocab_texts.append(pairs[i][2])
        domain_boost = vocab_boost_texts * int(cfg["tokenizer"]["domain_boost_factor"])
        e5_new_to_old, tok_stats = prune_e5_unigram_tokenizer(
            e5_snap,
            tok_dir,
            vocab_texts,
            domain_boost,
            target_vocab_size=vocab_size,
        )
    else:
        e5_new_to_old = list(
            json.loads((tok_dir / "vocab_mapping.json").read_text(encoding="utf-8"))[
                "new_to_old_ids"
            ]
        )
        tok_stats = {"pruned_vocab_size": len(e5_new_to_old), "cached": True}
    print(f"[edge-v2/vocab] E5 Unigram {vocab_size}: {tok_stats}", file=sys.stderr, flush=True)

    # 4. Initialize 12-layer intact E5-small Student with 256d output head
    e5_backbone = AutoModel.from_pretrained(
        str(e5_snap), dtype=torch.float32, attn_implementation="sdpa"
    )
    e5_backbone.config.vocab_size = len(e5_new_to_old)
    pad_idx = int(e5_backbone.config.pad_token_id or 1)
    with torch.no_grad():
        old_w = e5_backbone.embeddings.word_embeddings.weight.detach()
        new_emb = nn.Embedding(len(e5_new_to_old), old_w.shape[1], padding_idx=pad_idx)
        new_emb.weight.copy_(old_w[torch.tensor(e5_new_to_old, dtype=torch.long)])
        e5_backbone.embeddings.word_embeddings = new_emb

    output_dim = int(s_cfg["output_dim"])
    student = LiteEdgeE5Student(
        e5_backbone,
        hidden_size=int(e5_backbone.config.hidden_size),
        output_dim=output_dim,
        l2_eps=float(s_cfg["l2_eps"]),
    ).to(device)
    total_params = sum(p.numel() for p in student.parameters())
    print(
        f"[edge-v2] Init 12L E5-small ({vocab_size} vocab, {output_dim}d MRL): "
        f"{total_params:,} params",
        file=sys.stderr,
        flush=True,
    )

    # 5. Closed-form Ridge Procrustes init aligned to BGE-M3 PCA-256
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    n_proc = min(int(s_cfg["procrustes_samples"]), len(pairs))
    half_p = n_proc // 2
    init_texts = [f"query: {pairs[i][0]}" for i in range(half_p)] + [
        f"passage: {pairs[i][2]}" for i in range(half_p)
    ]
    raw_t = np.concatenate(
        [
            np.array(mm_a[:half_p], dtype=np.float32),
            np.array(mm_b[:half_p], dtype=np.float32),
        ],
        axis=0,
    )
    init_tvecs = torch.from_numpy(l2_norm_np(raw_t @ pca_np))  # [n_proc, 256]
    cos0 = ridge_procrustes_init_proj(student, tok, init_texts, init_tvecs, device)
    ep0_bench = evaluate_model_benchmarks(
        student, tok, e5_prompts, bench_dir, device, mrl_dims=(256, 128, 64)
    )
    print(
        f"[edge-v2] Epoch 0 (Procrustes cos0={cos0:.4f}) 256d retention: "
        f"{json.dumps(ep0_bench['256d']['retention_pct'])}",
        file=sys.stderr,
        flush=True,
    )

    # 6. Pre-tokenize all 2.4M texts
    max_len = int(s_cfg["max_seq_length"])
    tok.enable_truncation(max_length=max_len)
    tok.no_padding()
    print(f"[edge-v2] Pre-tokenizing {len(pairs) * 2:,} texts...", file=sys.stderr, flush=True)
    t_tok0 = time.perf_counter()
    ids_a: list[list[int]] = []
    ids_b: list[list[int]] = []
    pos_flags = np.array([p[4] for p in pairs], dtype=np.bool_)
    for s in range(0, len(pairs), 16384):
        chunk = pairs[s : s + 16384]
        ta = [f"{e5_prompts.get(pa, 'query: ')}{a}" for a, pa, _, _, _ in chunk]
        tb = [f"{e5_prompts.get(pb, 'passage: ')}{b}" for _, _, b, pb, _ in chunk]
        ids_a.extend(list(e.ids) for e in tok.encode_batch(ta))
        ids_b.extend(list(e.ids) for e in tok.encode_batch(tb))
    lengths = [max(len(ids_a[i]), len(ids_b[i])) for i in range(len(pairs))]
    print(
        f"[edge-v2] Pre-tokenized in {time.perf_counter() - t_tok0:.1f}s",
        file=sys.stderr,
        flush=True,
    )

    # 7. Training loop
    optimizer = torch.optim.AdamW(
        [
            {"params": list(student.backbone.parameters()), "lr": float(s_cfg["lr_backbone"])},
            {"params": list(student.proj_head.parameters()), "lr": float(s_cfg["lr_new"])},
        ],
        weight_decay=float(s_cfg["weight_decay"]),
    )
    epochs = int(s_cfg["epochs"])
    pbs = int(s_cfg["pair_batch_size"])
    steps_per_ep = math.ceil(len(train_indices) / pbs)
    total_steps = steps_per_ep * epochs
    warmup = max(1, int(total_steps * float(s_cfg["warmup_ratio"])))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.03, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

    def _collate(bi: list[int]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        seqs = [ids_a[i] for i in bi] + [ids_b[i] for i in bi]
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_idx, dtype=torch.long)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long)
        for r, sq in enumerate(seqs):
            ln = len(sq)
            inp[r, :ln] = torch.tensor(sq, dtype=torch.long)
            msk[r, :ln] = 1
        idx_arr = np.asarray(bi, dtype=np.int64)
        tv_a = torch.from_numpy(np.array(mm_a[idx_arr], dtype=np.float32))
        tv_b = torch.from_numpy(np.array(mm_b[idx_arr], dtype=np.float32))
        tv = torch.cat([tv_a, tv_b], dim=0)
        pm = torch.from_numpy(pos_flags[idx_arr])
        return (
            inp.to(device, non_blocking=True),
            msk.to(device, non_blocking=True),
            tv.to(device, non_blocking=True),
            pm.to(device, non_blocking=True),
        )

    @torch.no_grad()
    def _eval_val() -> tuple[float, float, float]:
        student.eval()
        tl = tc = tn = 0.0
        cnt = 0
        for s in range(0, len(val_indices), pbs):
            bi = val_indices[s : s + pbs]
            if len(bi) < 4:
                continue
            inp, msk, tv, pm = _collate(bi)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                sv = student(inp, msk)
            loss, cv, _, ncev = edge_v2_hybrid_loss(
                sv,
                tv,
                pca_basis_gpu,
                pm,
                kl_temp=float(s_cfg["kl_temperature"]),
                infonce_temp=float(s_cfg["infonce_temperature"]),
                w_cosine=float(s_cfg["w_cosine"]),
                w_kl_rank=float(s_cfg["w_kl_rank"]),
                w_infonce=float(s_cfg["w_infonce"]),
                w_rel_mse=float(s_cfg["w_rel_mse"]),
                w_mrl128=float(s_cfg["w_mrl128"]),
                w_mrl64=float(s_cfg["w_mrl64"]),
                l2_eps=float(s_cfg["l2_eps"]),
            )
            tl += float(loss.item()) * len(bi)
            tc += cv * len(bi)
            tn += ncev * len(bi)
            cnt += len(bi)
        return tl / max(cnt, 1), tc / max(cnt, 1), tn / max(cnt, 1)

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )
    rng = random.Random(seed)
    best_score = -1.0
    best_bench: dict[str, Any] = ep0_bench
    history: list[dict[str, Any]] = []
    ckpt_best_path = work_dir / "best_student_edge_v2_mit.pt"
    t_train0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        te = time.perf_counter()
        student.train()
        work = list(train_indices)
        work.sort(key=lambda idx: lengths[idx] + rng.randint(-6, 6))
        batches = [work[i : i + pbs] for i in range(0, len(work), pbs)]
        rng.shuffle(batches)

        tl = tc = tkl = tnce = 0.0
        seen = 0
        for step_idx, bi in enumerate(batches, start=1):
            if len(bi) < 4:
                continue
            inp, msk, tv, pm = _collate(bi)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                sv = student(inp, msk)
            loss, cv, klv, ncev = edge_v2_hybrid_loss(
                sv,
                tv,
                pca_basis_gpu,
                pm,
                kl_temp=float(s_cfg["kl_temperature"]),
                infonce_temp=float(s_cfg["infonce_temperature"]),
                w_cosine=float(s_cfg["w_cosine"]),
                w_kl_rank=float(s_cfg["w_kl_rank"]),
                w_infonce=float(s_cfg["w_infonce"]),
                w_rel_mse=float(s_cfg["w_rel_mse"]),
                w_mrl128=float(s_cfg["w_mrl128"]),
                w_mrl64=float(s_cfg["w_mrl64"]),
                l2_eps=float(s_cfg["l2_eps"]),
            )
            scaled_loss: Any = scaler.scale(loss)
            scaled_loss.backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tl += float(loss.item()) * len(bi)
            tc += cv * len(bi)
            tkl += klv * len(bi)
            tnce += ncev * len(bi)
            seen += len(bi)
            if step_idx % 2000 == 0:
                print(
                    f"[edge-v2] Ep {ep}/{epochs} step {step_idx}/{len(batches)} "
                    f"({time.perf_counter() - te:.0f}s) | loss={tl / seen:.4f} "
                    f"cos={tc / seen:.4f} kl={tkl / seen:.4f} nce={tnce / seen:.4f}",
                    file=sys.stderr,
                    flush=True,
                )

        vl, vc, vnce = _eval_val()
        bench = evaluate_model_benchmarks(
            student,
            tok,
            e5_prompts,
            bench_dir,
            device,
            max_seq_len=max_len,
            mrl_dims=(256, 128, 64),
        )
        sec = time.perf_counter() - te
        # Evaluate 256d full head as primary selection metric (plus 128d)
        comp_key = "256d" if "256d" in bench else "128d"
        comp = float(bench[comp_key]["composite"])
        mark = ""
        if comp >= best_score:
            best_score = comp
            best_bench = bench
            state_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            torch.save(
                {
                    "arch": "e5_small_pruned_16k",
                    "base_model_id": str(s_cfg["base_model_id"]),
                    "teacher_model_id": str(t_cfg["model_id"]),
                    "license": str(cfg.get("license", "MIT")),
                    "backbone_config": e5_backbone.config.to_dict(),
                    "keep_layers": int(s_cfg["keep_layers"]),
                    "vocab_size": vocab_size,
                    "output_dim": output_dim,
                    "mrl_dims": list(s_cfg["mrl_dims"]),
                    "l2_eps": float(s_cfg["l2_eps"]),
                    "state_dict": state_cpu,
                    "benchmark": bench,
                    "epoch": ep,
                },
                ckpt_best_path,
            )
            mark = " [BEST SAVED]"

        ret256 = bench["256d"]["retention_pct"]
        ret128 = bench["128d"]["retention_pct"]
        row = {
            "epoch": ep,
            "train_loss": round(tl / seen, 5),
            "train_cos": round(tc / seen, 4),
            "train_kl": round(tkl / seen, 4),
            "train_nce": round(tnce / seen, 4),
            "val_loss": round(vl, 5),
            "val_cos": round(vc, 4),
            "val_nce": round(vnce, 4),
            "bench_256d_ret": ret256,
            "bench_128d_ret": ret128,
            "sec": round(sec, 1),
        }
        history.append(row)
        print(
            f"[edge-v2] Ep {ep}/{epochs} ({sec:.1f}s) | tr_loss={row['train_loss']:.4f} "
            f"val_cos={row['val_cos']:.4f} val_nce={row['val_nce']:.4f} | "
            f"256d ret: comp={ret256['composite']}% iot_r5={ret256['iot_r5']}% "
            f"cli_r5={ret256['cli_r5']}% rag={ret256['rag_ndcg10']}% sts={ret256['sts']}% | "
            f"128d comp={ret128['composite']}%{mark}",
            file=sys.stderr,
            flush=True,
        )

    report = {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "tag": "lite_embed_edge_v2_mit_bge_m3_16k_256d",
        "license": str(cfg.get("license", "MIT")),
        "teacher_model_id": str(t_cfg["model_id"]),
        "gpu": gpu_name,
        "corpus_pairs": len(pairs),
        "corpus_sources": source_counts,
        "total_params": total_params,
        "train_sec": round(time.perf_counter() - t_train0, 1),
        "tokenizer_stats": tok_stats,
        "epoch0_procrustes_cos": round(cos0, 4),
        "best_score": round(best_score, 6),
        "best_benchmark": best_bench,
        "history": history,
        "save_path": str(ckpt_best_path),
    }
    rep_path = work_dir / "tier2_edge_v2_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[edge-v2] Done! Report saved to {rep_path}", file=sys.stderr, flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
