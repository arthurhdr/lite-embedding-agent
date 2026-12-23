"""Output vector compression: symmetric INT8, 1-bit Binary Bitpacking, and Hybrid Reranking."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

from lite_lab.compression.mrl import truncate_and_normalize
from lite_lab.config import load_tier1_config
from lite_lab.eval.datasets import RetrievalDataset, load_benchmark_suite
from lite_lab.eval.metrics import RetrievalMetrics, StsMetrics, _evaluate_subset
from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend

# Precomputed 8-bit popcount lookup table for fast exact Hamming distance in NumPy.
_POPCOUNT_LUT: NDArray[np.uint8] = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def quantize_vectors_int8(
    vectors: NDArray[np.float32],
    eps: float = 1e-12,
) -> tuple[NDArray[np.int8], NDArray[np.float32]]:
    """Per-vector symmetric INT8 quantization into [-127, 127].

    Args:
        vectors: Float32 embeddings of shape [N, D].

    Returns:
        (quantized_int8 [N, D], scales [N, 1]) such that vectors ≈ quantized_int8 * scales.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    max_abs = np.max(np.abs(arr), axis=1, keepdims=True)  # [N, 1]
    scales = np.maximum(max_abs / 127.0, np.float32(eps)).astype(np.float32)  # [N, 1]
    q = np.clip(np.rint(arr / scales), -127.0, 127.0).astype(np.int8)  # [N, D]
    return q, scales


def dequantize_vectors_int8(
    quantized: NDArray[np.int8],
    scales: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Reconstruct float32 approximations from symmetric INT8 vectors and scales."""
    return (quantized.astype(np.float32) * scales).astype(np.float32)


def int8_cosine_similarity_matrix(
    q_queries: NDArray[np.int8],
    q_corpus: NDArray[np.int8],
    eps: float = 1e-12,
) -> NDArray[np.float32]:
    """Compute exact integer-dot-product cosine similarity matrix [Q, C] over INT8 vectors."""
    dots = q_queries.astype(np.int32) @ q_corpus.astype(np.int32).T  # [Q, C]
    q_norms = np.maximum(
        np.linalg.norm(q_queries.astype(np.float64), axis=1, keepdims=True), eps
    )  # [Q, 1]
    c_norms = np.maximum(
        np.linalg.norm(q_corpus.astype(np.float64), axis=1, keepdims=True), eps
    )  # [C, 1]
    result: NDArray[np.float32] = (dots.astype(np.float64) / (q_norms @ c_norms.T)).astype(
        np.float32
    )
    return result


def binarize_and_bitpack(vectors: NDArray[np.float32]) -> NDArray[np.uint64]:
    """Binarize embeddings at zero threshold (v > 0 -> 1 else 0) and pack into uint64 words.

    Bit i is stored at word (i // 64), bit position (i % 64) (little-endian bit order),
    matching the Rust (`core-rs`) and C (`mcu-esp32`) bitpacking contract.

    Args:
        vectors: Float32 embeddings of shape [N, D] where D % 64 == 0.

    Returns:
        Packed uint64 array of shape [N, D // 64].
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_rows, dim = arr.shape
    if dim <= 0 or dim % 64 != 0:
        raise ValueError(f"Bitpacking requires dim > 0 divisible by 64, got dim={dim}")

    bits = (arr > 0.0).astype(np.uint64)  # [N, D]
    num_words = dim // 64
    reshaped = bits.reshape(n_rows, num_words, 64)  # [N, W, 64]
    shifts = np.arange(64, dtype=np.uint64)  # [64]
    packed: NDArray[np.uint64] = np.bitwise_or.reduce(reshaped << shifts, axis=2)  # [N, W]
    return packed


def hamming_distance_matrix(
    packed_queries: NDArray[np.uint64],
    packed_corpus: NDArray[np.uint64],
) -> NDArray[np.uint32]:
    """Compute exact pairwise Hamming distance matrix [Q, C] via XOR + popcount."""
    if packed_queries.ndim != 2 or packed_corpus.ndim != 2:
        raise ValueError("Packed arrays must be 2D [N, num_words].")
    if packed_queries.shape[1] != packed_corpus.shape[1]:
        raise ValueError("Packed word counts must match between queries and corpus.")

    # XOR: [Q, 1, W] ^ [1, C, W] -> [Q, C, W]
    xored = np.bitwise_xor(packed_queries[:, np.newaxis, :], packed_corpus[np.newaxis, :, :])
    as_bytes = np.ascontiguousarray(xored).view(np.uint8)  # [Q, C, W * 8]
    counts = _POPCOUNT_LUT[as_bytes].sum(axis=-1, dtype=np.uint32)  # [Q, C]
    return counts


def hamming_similarity_matrix(
    packed_queries: NDArray[np.uint64],
    packed_corpus: NDArray[np.uint64],
    dim: int,
) -> NDArray[np.float32]:
    """Convert Hamming distance in [0, dim] into similarity score in [-1.0, 1.0]."""
    dist = hamming_distance_matrix(packed_queries, packed_corpus)  # [Q, C]
    sim = 1.0 - (2.0 * dist.astype(np.float32) / float(dim))
    return sim.astype(np.float32)


def hybrid_rerank_similarity_matrix(
    packed_queries: NDArray[np.uint64],
    packed_corpus: NDArray[np.uint64],
    q_i8: NDArray[np.int8],
    c_i8: NDArray[np.int8],
    *,
    dim: int,
    top_k: int,
    eps: float = 1e-12,
) -> NDArray[np.float32]:
    """Two-stage hybrid search: Stage 1 filters Top-K via Hamming, Stage 2 rescores in INT8."""
    num_queries = packed_queries.shape[0]
    num_corpus = packed_corpus.shape[0]
    effective_k = max(1, min(top_k, num_corpus))

    ham_sim = hamming_similarity_matrix(packed_queries, packed_corpus, dim=dim)  # [Q, C]
    i8_sim = int8_cosine_similarity_matrix(q_i8, c_i8, eps=eps)  # [Q, C]

    # Non-selected candidates receive -2.0 so they strictly trail any rescored candidate in [-1, 1].
    hybrid = np.full((num_queries, num_corpus), -2.0, dtype=np.float32)
    for row_idx in range(num_queries):
        # Stable descending sort on Hamming similarity to pick Top-K stage-1 candidates
        top_candidates = np.argsort(-ham_sim[row_idx], kind="mergesort")[:effective_k]
        hybrid[row_idx, top_candidates] = i8_sim[row_idx, top_candidates]
    return hybrid


def _metrics_from_sim_matrix(
    sim_matrix: NDArray[np.float32],
    dataset: RetrievalDataset,
) -> RetrievalMetrics:
    relevant_id_lists = [q.relevant_ids for q in dataset.queries]
    corpus_ids = [d.doc_id for d in dataset.corpus]
    cl_flags = [q.cross_lingual for q in dataset.queries]
    all_indices = list(range(len(relevant_id_lists)))
    r1, r3, r5, ndcg10, mrr10, margin = _evaluate_subset(
        sim_matrix, relevant_id_lists, corpus_ids, all_indices
    )
    cl_indices = [idx for idx, flag in enumerate(cl_flags) if flag]
    cl_r1, _, _, cl_ndcg10, _, _ = _evaluate_subset(
        sim_matrix, relevant_id_lists, corpus_ids, cl_indices
    )
    return RetrievalMetrics(
        num_queries=len(relevant_id_lists),
        num_corpus=len(corpus_ids),
        recall_at_1=r1,
        recall_at_3=r3,
        recall_at_5=r5,
        ndcg_at_10=ndcg10,
        mrr_at_10=mrr10,
        top1_top2_margin_mean=margin,
        cross_lingual_recall_at_1=cl_r1,
        cross_lingual_ndcg_at_10=cl_ndcg10,
    )


def _sts_from_scores(
    pred_scores: NDArray[np.float64],
    gold_scores: Sequence[float],
    lang_pairs: Sequence[str],
) -> StsMetrics:
    gold_arr = np.asarray(gold_scores, dtype=np.float64)
    stat = float(spearmanr(pred_scores, gold_arr).statistic)
    overall = stat if np.isfinite(stat) else 0.0
    by_lang: dict[str, float] = {}
    for lp in sorted(set(lang_pairs)):
        idxs = [i for i, tag in enumerate(lang_pairs) if tag == lp]
        sub = float(spearmanr(pred_scores[idxs], gold_arr[idxs]).statistic)
        by_lang[lp] = round((sub if np.isfinite(sub) else 0.0) * 100.0, 2)
    return StsMetrics(
        num_pairs=len(gold_scores),
        spearman_rho=overall,
        spearman_x100=overall * 100.0,
        by_lang_pair_x100=by_lang,
    )


def _eval_mode_at_dim(
    *,
    mode: str,
    dim: int,
    rerank_top_k: int,
    suite: Any,
    raw_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]],
    l2_eps: float,
    base_composite: float,
    base_r5: float,
) -> dict[str, Any]:
    retrieval_out: dict[str, RetrievalMetrics] = {}
    for key, ds in (
        ("iot_intents", suite.iot_intents),
        ("cli_scripting", suite.cli_scripting),
        ("personal_rag", suite.personal_rag),
    ):
        q_raw, c_raw = raw_cache[key]
        q_f32 = truncate_and_normalize(q_raw, dim, eps=l2_eps)
        c_f32 = truncate_and_normalize(c_raw, dim, eps=l2_eps)

        if mode == "fp32":
            sim = (q_f32 @ c_f32.T).astype(np.float32)
        elif mode == "int8_vec":
            q_i8, _ = quantize_vectors_int8(q_f32, eps=l2_eps)
            c_i8, _ = quantize_vectors_int8(c_f32, eps=l2_eps)
            sim = int8_cosine_similarity_matrix(q_i8, c_i8, eps=l2_eps)
        elif mode == "binary_1bit":
            q_bits = binarize_and_bitpack(q_f32)
            c_bits = binarize_and_bitpack(c_f32)
            sim = hamming_similarity_matrix(q_bits, c_bits, dim=dim)
        elif mode == "hybrid_1bit_int8":
            q_bits = binarize_and_bitpack(q_f32)
            c_bits = binarize_and_bitpack(c_f32)
            q_i8, _ = quantize_vectors_int8(q_f32, eps=l2_eps)
            c_i8, _ = quantize_vectors_int8(c_f32, eps=l2_eps)
            sim = hybrid_rerank_similarity_matrix(
                q_bits, c_bits, q_i8, c_i8, dim=dim, top_k=rerank_top_k, eps=l2_eps
            )
        else:
            raise ValueError(f"Unknown vector compression mode: {mode}")

        retrieval_out[key] = _metrics_from_sim_matrix(sim, ds)

    # STS pairwise scores
    sts_a_raw, sts_b_raw = raw_cache["sts_sanity"]
    sts_a = truncate_and_normalize(sts_a_raw, dim, eps=l2_eps)
    sts_b = truncate_and_normalize(sts_b_raw, dim, eps=l2_eps)
    if mode == "fp32":
        pred_sts = np.sum(sts_a * sts_b, axis=1).astype(np.float64)
        bytes_per_vec = dim * 4
    elif mode in ("int8_vec", "hybrid_1bit_int8"):
        qa, _ = quantize_vectors_int8(sts_a, eps=l2_eps)
        qb, _ = quantize_vectors_int8(sts_b, eps=l2_eps)
        dots = np.sum(qa.astype(np.int32) * qb.astype(np.int32), axis=1).astype(np.float64)
        na = np.maximum(np.linalg.norm(qa.astype(np.float64), axis=1), l2_eps)
        nb = np.maximum(np.linalg.norm(qb.astype(np.float64), axis=1), l2_eps)
        pred_sts = dots / (na * nb)
        bytes_per_vec = dim if mode == "int8_vec" else (dim + dim // 8)
    else:  # binary_1bit
        pa = binarize_and_bitpack(sts_a)
        pb = binarize_and_bitpack(sts_b)
        xored = np.bitwise_xor(pa, pb)
        dists = _POPCOUNT_LUT[np.ascontiguousarray(xored).view(np.uint8)].sum(axis=-1)
        pred_sts = 1.0 - (2.0 * dists.astype(np.float64) / float(dim))
        bytes_per_vec = dim // 8

    sts_m = _sts_from_scores(
        pred_sts,
        [p.score for p in suite.sts_sanity.pairs],
        [p.lang_pair for p in suite.sts_sanity.pairs],
    )

    iot_m = retrieval_out["iot_intents"]
    cli_m = retrieval_out["cli_scripting"]
    rag_m = retrieval_out["personal_rag"]
    composite = (iot_m.recall_at_1 + cli_m.ndcg_at_10 + rag_m.ndcg_at_10 + sts_m.spearman_rho) / 4.0
    mean_r5 = (iot_m.recall_at_5 + cli_m.recall_at_5 + rag_m.recall_at_5) / 3.0

    return {
        "mode": mode,
        "dim": dim,
        "rerank_top_k": rerank_top_k if mode == "hybrid_1bit_int8" else None,
        "bytes_per_vector": bytes_per_vec,
        "index_reduction_vs_fp32_768d": round(3072.0 / float(bytes_per_vec), 2),
        "iot_intents": dataclasses.asdict(iot_m),
        "cli_scripting": dataclasses.asdict(cli_m),
        "personal_rag": dataclasses.asdict(rag_m),
        "sts_sanity": dataclasses.asdict(sts_m),
        "mean_recall_at_5": round(mean_r5, 6),
        "composite_score": round(composite, 6),
        "retention_composite_vs_base00_pct": round((composite / base_composite) * 100.0, 2),
        "retention_recall_at_5_vs_base00_pct": round((mean_r5 / base_r5) * 100.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate INT8 vector, 1-bit Binary, and Hybrid Rerank on an ONNX model."
    )
    parser.add_argument("--config", required=True, help="Path to configs/tier1_mrl_int8.yaml.")
    parser.add_argument("--model-dir", required=True, help="Exported/quantized ONNX directory.")
    parser.add_argument("--label", default="quantized", help="Short label for output report.")
    args = parser.parse_args()

    cfg = load_tier1_config(Path(args.config).resolve())
    base = cfg.baseline
    suite = load_benchmark_suite(cfg.repo_root, base.datasets)

    # Load BASE-00 reference composite & R@5 from latest baseline report if present
    base_latest = (
        cfg.repo_root / base.output.artifacts_dir / f"{base.output.report_prefix}_latest.json"
    )
    if base_latest.is_file():
        base_rep = json.loads(base_latest.read_text(encoding="utf-8"))
        base_comp = float(base_rep["quality"]["composite_score"])
        q = base_rep["quality"]
        base_r5 = (
            float(q["iot_intents"]["recall_at_5"])
            + float(q["cli_scripting"]["recall_at_5"])
            + float(q["personal_rag"]["recall_at_5"])
        ) / 3.0
    else:
        base_comp = 0.938087
        base_r5 = 0.99

    model_dir = Path(args.model_dir).resolve()
    backend = OnnxEmbeddingBackend(model_dir, num_threads=base.runtime.threads_multi)
    bs = base.runtime.batch_size_index

    print(
        f"[lite-lab/binary] Encoding 4 benchmark domains once with {model_dir.name}...",
        file=sys.stderr,
        flush=True,
    )
    raw_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = {
        "iot_intents": (
            backend.encode(
                [q.query for q in suite.iot_intents.queries],
                prompt_name=base.model.prompts.query,
                batch_size=bs,
            ),
            backend.encode(
                [d.text for d in suite.iot_intents.corpus],
                prompt_name=base.model.prompts.document,
                batch_size=bs,
            ),
        ),
        "cli_scripting": (
            backend.encode(
                [q.query for q in suite.cli_scripting.queries],
                prompt_name=base.model.prompts.query,
                batch_size=bs,
            ),
            backend.encode(
                [d.text for d in suite.cli_scripting.corpus],
                prompt_name=base.model.prompts.document,
                batch_size=bs,
            ),
        ),
        "personal_rag": (
            backend.encode(
                [q.query for q in suite.personal_rag.queries],
                prompt_name=base.model.prompts.query,
                batch_size=bs,
            ),
            backend.encode(
                [d.text for d in suite.personal_rag.corpus],
                prompt_name=base.model.prompts.document,
                batch_size=bs,
            ),
        ),
        "sts_sanity": (
            backend.encode(
                [p.text_a for p in suite.sts_sanity.pairs],
                prompt_name=base.model.prompts.sts,
                batch_size=bs,
            ),
            backend.encode(
                [p.text_b for p in suite.sts_sanity.pairs],
                prompt_name=base.model.prompts.sts,
                batch_size=bs,
            ),
        ),
    }

    rows: list[dict[str, Any]] = []
    for dim in cfg.quantization.vector_eval_dims:
        for mode in ("fp32", "int8_vec", "binary_1bit", "hybrid_1bit_int8"):
            rows.append(
                _eval_mode_at_dim(
                    mode=mode,
                    dim=dim,
                    rerank_top_k=cfg.quantization.rerank_top_k,
                    suite=suite,
                    raw_cache=raw_cache,
                    l2_eps=base.model.l2_eps,
                    base_composite=base_comp,
                    base_r5=base_r5,
                )
            )

    report = {
        "stage": "2.4_vector_compression_and_hybrid_rerank",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "model_dir": str(model_dir),
        "model_manifest": backend.manifest,
        "base00_reference": {"composite_score": base_comp, "mean_recall_at_5": base_r5},
        "results": rows,
    }

    artifacts_dir = cfg.repo_root / cfg.output.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_file = artifacts_dir / f"{cfg.output.binary_report_prefix}_{args.label}_latest.json"
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_file.write_text(serialized, encoding="utf-8")
    print(f"[lite-lab/binary] Report saved to {out_file}", file=sys.stderr, flush=True)
    print(serialized, file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
