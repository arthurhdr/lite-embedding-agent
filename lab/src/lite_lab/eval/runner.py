"""Reproducible scientific baseline benchmark runner (Phase 1 — BENCHMARK.md)."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lite_lab.baseline.gemma_loader import EmbeddingGemmaBaseline, set_global_determinism
from lite_lab.config import BaselineConfig, load_baseline_config, load_hf_token
from lite_lab.eval.datasets import BenchmarkSuite, RetrievalDataset, load_benchmark_suite
from lite_lab.eval.metrics import RetrievalMetrics, compute_retrieval_metrics, compute_sts_metrics
from lite_lab.eval.profiler import (
    measure_cold_start_subprocess,
    measure_warm_latency,
    read_process_peak_rss_mb,
)


def _git_commit_short(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return "unknown"


def _package_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _collect_environment_metadata(repo_root: Path) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count() or 1,
        "git_commit": _git_commit_short(repo_root),
        "packages": {
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "sentence_transformers": _package_version("sentence-transformers"),
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
            "safetensors": _package_version("safetensors"),
        },
    }


def _eval_retrieval_domain(
    model: EmbeddingGemmaBaseline,
    dataset: RetrievalDataset,
    *,
    query_prompt: str,
    doc_prompt: str,
    batch_size: int,
    l2_eps: float,
) -> RetrievalMetrics:
    corpus_texts = [doc.text for doc in dataset.corpus]
    corpus_ids = [doc.doc_id for doc in dataset.corpus]
    query_texts = [q.query for q in dataset.queries]
    relevant_lists = [q.relevant_ids for q in dataset.queries]
    cl_flags = [q.cross_lingual for q in dataset.queries]

    corpus_emb = model.encode(corpus_texts, prompt_name=doc_prompt, batch_size=batch_size)
    query_emb = model.encode(query_texts, prompt_name=query_prompt, batch_size=batch_size)

    return compute_retrieval_metrics(
        query_embeddings=query_emb,
        corpus_embeddings=corpus_emb,
        relevant_id_lists=relevant_lists,
        corpus_ids=corpus_ids,
        cross_lingual_flags=cl_flags,
        eps=l2_eps,
    )


def _select_latency_samples(suite: BenchmarkSuite, count: int) -> list[str]:
    """Build a deterministic cross-domain sample list for BS=1 latency measurement."""
    pool = (
        [q.query for q in suite.iot_intents.queries[:20]]
        + [q.query for q in suite.cli_scripting.queries[:15]]
        + [q.query for q in suite.personal_rag.queries[:15]]
    )
    if not pool:
        raise ValueError("Empty benchmark suite pool for latency sampling.")
    samples = [pool[i % len(pool)] for i in range(count)]
    return samples


def run_baseline_benchmark(
    cfg: BaselineConfig,
    config_path: Path,
    *,
    skip_cold_start: bool = False,
) -> dict[str, Any]:
    """Run full Phase 1 baseline benchmark and return structured JSON-ready report."""
    set_global_determinism(cfg.seed)
    hf_token = load_hf_token(cfg.repo_root)

    print(
        f"[lite-lab] Loading & verifying benchmark datasets from {cfg.datasets.root_dir}...",
        file=sys.stderr,
        flush=True,
    )
    suite = load_benchmark_suite(cfg.repo_root, cfg.datasets)

    print(
        f"[lite-lab] Loading model {cfg.model.model_id} (dtype={cfg.model.dtype}, "
        f"threads={cfg.runtime.threads_single})...",
        file=sys.stderr,
        flush=True,
    )
    model = EmbeddingGemmaBaseline(
        cfg.model,
        hf_token=hf_token,
        num_threads=cfg.runtime.threads_single,
    )
    disk_bytes, cache_dir = model.disk_footprint()

    # 1. Latency benchmarks — 1 thread (BS=1 interactive, mandatory per BENCHMARK.md)
    latency_samples = _select_latency_samples(suite, cfg.runtime.latency_sample_count)
    print(
        f"[lite-lab] Measuring warm latency (1 thread, BS=1, warmup={cfg.runtime.warmup_runs}, "
        f"n={len(latency_samples)})...",
        file=sys.stderr,
        flush=True,
    )
    lat_1t_bs1 = measure_warm_latency(
        lambda batch, bs: model.encode(batch, prompt_name=cfg.model.prompts.query, batch_size=bs),
        latency_samples,
        num_threads=cfg.runtime.threads_single,
        warmup_runs=cfg.runtime.warmup_runs,
        batch_size=cfg.runtime.batch_size_interactive,
    )

    # 2. Multi-thread latency (PROF-DEV N threads, BS=1 and BS=32)
    effective_multi = model.set_num_threads(cfg.runtime.threads_multi)
    print(
        f"[lite-lab] Measuring warm latency ({effective_multi} threads, BS=1 and "
        f"BS={cfg.runtime.batch_size_index})...",
        file=sys.stderr,
        flush=True,
    )
    lat_mt_bs1 = measure_warm_latency(
        lambda batch, bs: model.encode(batch, prompt_name=cfg.model.prompts.query, batch_size=bs),
        latency_samples,
        num_threads=effective_multi,
        warmup_runs=cfg.runtime.warmup_runs,
        batch_size=cfg.runtime.batch_size_interactive,
    )
    lat_mt_batch = measure_warm_latency(
        lambda batch, bs: model.encode(
            batch, prompt_name=cfg.model.prompts.document, batch_size=bs
        ),
        latency_samples,
        num_threads=effective_multi,
        warmup_runs=2,
        batch_size=cfg.runtime.batch_size_index,
    )

    # 3. Quality evaluation across all 4 domains (deterministic in float32; multi-thread for speed)
    eval_bs = cfg.runtime.batch_size_index
    print("[lite-lab] Evaluating domain 1/4: IOT-INTENT...", file=sys.stderr, flush=True)
    iot_metrics = _eval_retrieval_domain(
        model,
        suite.iot_intents,
        query_prompt=cfg.model.prompts.query,
        doc_prompt=cfg.model.prompts.document,
        batch_size=eval_bs,
        l2_eps=cfg.model.l2_eps,
    )

    print("[lite-lab] Evaluating domain 2/4: CLI-SCRIPT...", file=sys.stderr, flush=True)
    cli_metrics = _eval_retrieval_domain(
        model,
        suite.cli_scripting,
        query_prompt=cfg.model.prompts.query,
        doc_prompt=cfg.model.prompts.document,
        batch_size=eval_bs,
        l2_eps=cfg.model.l2_eps,
    )

    print("[lite-lab] Evaluating domain 3/4: LOCAL-RAG...", file=sys.stderr, flush=True)
    rag_metrics = _eval_retrieval_domain(
        model,
        suite.personal_rag,
        query_prompt=cfg.model.prompts.query,
        doc_prompt=cfg.model.prompts.document,
        batch_size=eval_bs,
        l2_eps=cfg.model.l2_eps,
    )

    print("[lite-lab] Evaluating domain 4/4: STS-CONTROL...", file=sys.stderr, flush=True)
    sts_texts_a = [p.text_a for p in suite.sts_sanity.pairs]
    sts_texts_b = [p.text_b for p in suite.sts_sanity.pairs]
    sts_scores = [p.score for p in suite.sts_sanity.pairs]
    sts_lang_pairs = [p.lang_pair for p in suite.sts_sanity.pairs]
    emb_a = model.encode(sts_texts_a, prompt_name=cfg.model.prompts.sts, batch_size=eval_bs)
    emb_b = model.encode(sts_texts_b, prompt_name=cfg.model.prompts.sts, batch_size=eval_bs)
    sts_metrics = compute_sts_metrics(
        emb_a,
        emb_b,
        sts_scores,
        lang_pairs=sts_lang_pairs,
        eps=cfg.model.l2_eps,
    )

    eval_process_peak_rss_mb = read_process_peak_rss_mb()

    # 4. Isolated OS-level Cold-Start latency + clean subprocess Peak RSS (1 thread)
    cold_start_dict: dict[str, Any] | None = None
    if not skip_cold_start:
        print(
            f"[lite-lab] Measuring OS cold-start latency ({cfg.runtime.cold_start_runs} isolated "
            f"subprocesses, 1 thread)...",
            file=sys.stderr,
            flush=True,
        )
        cold_metrics = measure_cold_start_subprocess(
            config_path=config_path,
            num_threads=cfg.runtime.threads_single,
            runs=cfg.runtime.cold_start_runs,
            probe_text=suite.iot_intents.queries[0].query,
        )
        cold_start_dict = dataclasses.asdict(cold_metrics)

    composite_score = (
        iot_metrics.recall_at_1
        + cli_metrics.ndcg_at_10
        + rag_metrics.ndcg_at_10
        + sts_metrics.spearman_rho
    ) / 4.0

    report: dict[str, Any] = {
        "experiment_id": cfg.experiment_id,
        "tier": cfg.tier,
        "description": cfg.description,
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "seed": cfg.seed,
        "profile_id": cfg.runtime.profile_id,
        "config_file": str(config_path.relative_to(cfg.repo_root)),
        "environment": _collect_environment_metadata(cfg.repo_root),
        "model": {
            "model_id": cfg.model.model_id,
            "dtype": cfg.model.dtype,
            "max_seq_length": cfg.model.max_seq_length,
            "embedding_dim": model.embedding_dim,
            "bytes_per_vector": model.embedding_dim * model.dtype_bytes,
            "disk_size_bytes": disk_bytes,
            "disk_size_mb": round(disk_bytes / (1024.0 * 1024.0), 2),
            "cache_dir": cache_dir,
            "available_prompts": sorted(model.available_prompts.keys()),
        },
        "datasets": {
            "manifest_version": suite.manifest_version,
            "file_sha256": suite.file_hashes,
            "total_eval_samples": (
                iot_metrics.num_queries
                + cli_metrics.num_queries
                + rag_metrics.num_queries
                + sts_metrics.num_pairs
            ),
        },
        "resources": {
            "eval_process_peak_rss_mb": round(eval_process_peak_rss_mb, 2),
            "single_inference_peak_rss_mb": (
                round(float(cold_start_dict["subprocess_peak_rss_mb_max"]), 2)
                if cold_start_dict is not None
                else None
            ),
            "cold_start_1t": cold_start_dict,
            "warm_latency_1t_bs1": dataclasses.asdict(lat_1t_bs1),
            "warm_latency_mt_bs1": dataclasses.asdict(lat_mt_bs1),
            "warm_latency_mt_batch": dataclasses.asdict(lat_mt_batch),
        },
        "quality": {
            "iot_intents": dataclasses.asdict(iot_metrics),
            "cli_scripting": dataclasses.asdict(cli_metrics),
            "personal_rag": dataclasses.asdict(rag_metrics),
            "sts_sanity": dataclasses.asdict(sts_metrics),
            "composite_score": round(composite_score, 6),
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run lite-lab official baseline benchmark.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment YAML config (e.g., configs/baseline_gemma.yaml).",
    )
    parser.add_argument(
        "--skip-cold-start",
        action="store_true",
        help="Skip isolated subprocess cold-start measurement (for quick local debugging only).",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = load_baseline_config(config_path)
    report = run_baseline_benchmark(cfg, config_path, skip_cold_start=args.skip_cold_start)

    artifacts_dir = cfg.repo_root / cfg.output.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = artifacts_dir / f"{cfg.output.report_prefix}_{ts}.json"
    latest_file = artifacts_dir / f"{cfg.output.report_prefix}_latest.json"

    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_file.write_text(serialized, encoding="utf-8")
    latest_file.write_text(serialized, encoding="utf-8")

    print(f"[lite-lab] Report saved to {out_file}", file=sys.stderr, flush=True)
    print(serialized, file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
