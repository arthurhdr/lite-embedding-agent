"""Matryoshka Representation Learning (MRL) truncation + mandatory L2 renormalization."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lite_lab.baseline.gemma_loader import (
    EmbeddingGemmaBaseline,
    l2_normalize_vectors,
    set_global_determinism,
)
from lite_lab.config import Tier1Config, load_hf_token, load_tier1_config
from lite_lab.eval.datasets import BenchmarkSuite, RetrievalDataset, load_benchmark_suite
from lite_lab.eval.metrics import (
    RetrievalMetrics,
    StsMetrics,
    compute_retrieval_metrics,
    compute_sts_metrics,
)


def truncate_and_normalize(
    vectors: NDArray[np.float32],
    target_dim: int,
    eps: float = 1e-12,
) -> NDArray[np.float32]:
    """Slice first `target_dim` dimensions and re-apply L2 normalization (DEFINITIONS.md).

    Args:
        vectors: Float32 embeddings of shape [batch_size, full_dim] or [full_dim].
        target_dim: Target MRL dimension (0 < target_dim <= full_dim).
        eps: Numerical stability floor (default 1e-12).

    Returns:
        L2-normalized float32 embeddings of shape [batch_size, target_dim] or [target_dim].
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D array for MRL truncation, got shape {arr.shape}")

    full_dim = int(arr.shape[-1])
    if target_dim <= 0 or target_dim > full_dim:
        raise ValueError(f"target_dim must be in [1, {full_dim}], got {target_dim}")

    sliced = arr[..., :target_dim]  # [..., target_dim]
    return l2_normalize_vectors(sliced, eps=eps)


def _encode_retrieval_embeddings(
    model: EmbeddingGemmaBaseline,
    dataset: RetrievalDataset,
    *,
    query_prompt: str,
    doc_prompt: str,
    batch_size: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    corpus_texts = [doc.text for doc in dataset.corpus]
    query_texts = [q.query for q in dataset.queries]
    corpus_emb = model.encode(corpus_texts, prompt_name=doc_prompt, batch_size=batch_size)
    query_emb = model.encode(query_texts, prompt_name=query_prompt, batch_size=batch_size)
    return query_emb, corpus_emb


def _eval_at_dim(
    dim: int,
    suite: BenchmarkSuite,
    raw_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]],
    *,
    l2_eps: float,
    dtype_bytes: int,
    full_dim: int,
) -> dict[str, Any]:
    iot_q, iot_c = raw_cache["iot_intents"]
    cli_q, cli_c = raw_cache["cli_scripting"]
    rag_q, rag_c = raw_cache["personal_rag"]
    sts_a, sts_b = raw_cache["sts_sanity"]

    iot_m: RetrievalMetrics = compute_retrieval_metrics(
        query_embeddings=truncate_and_normalize(iot_q, dim, eps=l2_eps),
        corpus_embeddings=truncate_and_normalize(iot_c, dim, eps=l2_eps),
        relevant_id_lists=[q.relevant_ids for q in suite.iot_intents.queries],
        corpus_ids=[d.doc_id for d in suite.iot_intents.corpus],
        cross_lingual_flags=[q.cross_lingual for q in suite.iot_intents.queries],
        eps=l2_eps,
    )
    cli_m: RetrievalMetrics = compute_retrieval_metrics(
        query_embeddings=truncate_and_normalize(cli_q, dim, eps=l2_eps),
        corpus_embeddings=truncate_and_normalize(cli_c, dim, eps=l2_eps),
        relevant_id_lists=[q.relevant_ids for q in suite.cli_scripting.queries],
        corpus_ids=[d.doc_id for d in suite.cli_scripting.corpus],
        cross_lingual_flags=[q.cross_lingual for q in suite.cli_scripting.queries],
        eps=l2_eps,
    )
    rag_m: RetrievalMetrics = compute_retrieval_metrics(
        query_embeddings=truncate_and_normalize(rag_q, dim, eps=l2_eps),
        corpus_embeddings=truncate_and_normalize(rag_c, dim, eps=l2_eps),
        relevant_id_lists=[q.relevant_ids for q in suite.personal_rag.queries],
        corpus_ids=[d.doc_id for d in suite.personal_rag.corpus],
        cross_lingual_flags=[q.cross_lingual for q in suite.personal_rag.queries],
        eps=l2_eps,
    )
    sts_m: StsMetrics = compute_sts_metrics(
        embeddings_a=truncate_and_normalize(sts_a, dim, eps=l2_eps),
        embeddings_b=truncate_and_normalize(sts_b, dim, eps=l2_eps),
        gold_scores=[p.score for p in suite.sts_sanity.pairs],
        lang_pairs=[p.lang_pair for p in suite.sts_sanity.pairs],
        eps=l2_eps,
    )

    composite = (iot_m.recall_at_1 + cli_m.ndcg_at_10 + rag_m.ndcg_at_10 + sts_m.spearman_rho) / 4.0
    mean_r5 = (iot_m.recall_at_5 + cli_m.recall_at_5 + rag_m.recall_at_5) / 3.0
    bytes_per_vector = dim * dtype_bytes
    index_reduction = float(full_dim * dtype_bytes) / float(bytes_per_vector)

    return {
        "experiment_id": f"T1-MRL-{dim}" if dim < full_dim else "BASE-00-CHECK",
        "dim": dim,
        "bytes_per_vector": bytes_per_vector,
        "index_reduction_vs_fp32_full": round(index_reduction, 2),
        "iot_intents": dataclasses.asdict(iot_m),
        "cli_scripting": dataclasses.asdict(cli_m),
        "personal_rag": dataclasses.asdict(rag_m),
        "sts_sanity": dataclasses.asdict(sts_m),
        "mean_recall_at_5": round(mean_r5, 6),
        "composite_score": round(composite, 6),
    }


def run_mrl_curve(cfg: Tier1Config, config_path: Path) -> dict[str, Any]:
    """Evaluate pure FP32 Matryoshka truncation across all configured dimensions."""
    base = cfg.baseline
    set_global_determinism(base.seed)
    hf_token = load_hf_token(cfg.repo_root)

    print("[lite-lab/mrl] Verifying benchmark datasets...", file=sys.stderr, flush=True)
    suite = load_benchmark_suite(cfg.repo_root, base.datasets)

    print(
        f"[lite-lab/mrl] Loading {base.model.model_id} (FP32) to compute full embeddings once...",
        file=sys.stderr,
        flush=True,
    )
    model = EmbeddingGemmaBaseline(
        base.model,
        hf_token=hf_token,
        num_threads=base.runtime.threads_multi,
    )
    full_dim = model.embedding_dim
    batch_size = base.runtime.batch_size_index

    raw_cache: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
    print("[lite-lab/mrl] Encoding 1/4: IOT-INTENT...", file=sys.stderr, flush=True)
    raw_cache["iot_intents"] = _encode_retrieval_embeddings(
        model,
        suite.iot_intents,
        query_prompt=base.model.prompts.query,
        doc_prompt=base.model.prompts.document,
        batch_size=batch_size,
    )
    print("[lite-lab/mrl] Encoding 2/4: CLI-SCRIPT...", file=sys.stderr, flush=True)
    raw_cache["cli_scripting"] = _encode_retrieval_embeddings(
        model,
        suite.cli_scripting,
        query_prompt=base.model.prompts.query,
        doc_prompt=base.model.prompts.document,
        batch_size=batch_size,
    )
    print("[lite-lab/mrl] Encoding 3/4: LOCAL-RAG...", file=sys.stderr, flush=True)
    raw_cache["personal_rag"] = _encode_retrieval_embeddings(
        model,
        suite.personal_rag,
        query_prompt=base.model.prompts.query,
        doc_prompt=base.model.prompts.document,
        batch_size=batch_size,
    )
    print("[lite-lab/mrl] Encoding 4/4: STS-CONTROL...", file=sys.stderr, flush=True)
    emb_a = model.encode(
        [p.text_a for p in suite.sts_sanity.pairs],
        prompt_name=base.model.prompts.sts,
        batch_size=batch_size,
    )
    emb_b = model.encode(
        [p.text_b for p in suite.sts_sanity.pairs],
        prompt_name=base.model.prompts.sts,
        batch_size=batch_size,
    )
    raw_cache["sts_sanity"] = (emb_a, emb_b)

    dims_to_eval = [full_dim, *(d for d in cfg.mrl.dims if d < full_dim)]
    results_by_dim: list[dict[str, Any]] = []
    for dim in dims_to_eval:
        print(f"[lite-lab/mrl] Evaluating MRL dim={dim}...", file=sys.stderr, flush=True)
        results_by_dim.append(
            _eval_at_dim(
                dim=dim,
                suite=suite,
                raw_cache=raw_cache,
                l2_eps=base.model.l2_eps,
                dtype_bytes=model.dtype_bytes,
                full_dim=full_dim,
            )
        )

    base_entry = results_by_dim[0]
    base_comp = float(base_entry["composite_score"])
    base_r5 = float(base_entry["mean_recall_at_5"])
    for entry in results_by_dim:
        entry["retention_composite_pct"] = round(
            (float(entry["composite_score"]) / base_comp) * 100.0, 2
        )
        entry["retention_recall_at_5_pct"] = round(
            (float(entry["mean_recall_at_5"]) / base_r5) * 100.0, 2
        )

    return {
        "experiment_group": cfg.experiment_group,
        "stage": "2.1_mrl_fp32_curve",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "seed": base.seed,
        "config_file": str(config_path.relative_to(cfg.repo_root)),
        "model_id": base.model.model_id,
        "dtype": base.model.dtype,
        "full_dim": full_dim,
        "dataset_manifest_version": suite.manifest_version,
        "results": results_by_dim,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FP32 Matryoshka (MRL) dimension curve.")
    parser.add_argument("--config", required=True, help="Path to configs/tier1_mrl_int8.yaml.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_tier1_config(config_path)
    report = run_mrl_curve(cfg, config_path)

    artifacts_dir = cfg.repo_root / cfg.output.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = artifacts_dir / f"{cfg.output.mrl_report_prefix}_{ts}.json"
    latest_file = artifacts_dir / f"{cfg.output.mrl_report_prefix}_latest.json"

    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_file.write_text(serialized, encoding="utf-8")
    latest_file.write_text(serialized, encoding="utf-8")

    print(f"[lite-lab/mrl] Report saved to {out_file}", file=sys.stderr, flush=True)
    print(serialized, file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
