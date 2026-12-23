"""Reusable benchmark runner for exported ONNX models (FP32 / INT8 / INT4)."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from lite_lab.config import Tier1Config, load_tier1_config
from lite_lab.eval.datasets import BenchmarkSuite, RetrievalDataset, load_benchmark_suite
from lite_lab.eval.metrics import RetrievalMetrics, compute_retrieval_metrics, compute_sts_metrics
from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend
from lite_lab.eval.profiler import (
    ColdStartMetrics,
    measure_warm_latency,
    read_process_peak_rss_mb,
)


def _measure_onnx_cold_start(
    model_dir: Path,
    *,
    num_threads: int,
    runs: int,
    prompt_name: str,
    probe_text: str,
    target_dim: int | None,
) -> ColdStartMetrics:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(num_threads)
    env["OPENBLAS_NUM_THREADS"] = str(num_threads)
    env["MKL_NUM_THREADS"] = str(num_threads)
    env["TOKENIZERS_PARALLELISM"] = "false"

    cmd = [
        sys.executable,
        "-m",
        "lite_lab.eval._onnx_cold_start_probe",
        "--model-dir",
        str(model_dir),
        "--threads",
        str(num_threads),
        "--prompt",
        prompt_name,
        "--text",
        probe_text,
    ]
    if target_dim is not None:
        cmd.extend(["--dim", str(target_dim)])

    runs_ms: list[float] = []
    rss_samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        runs_ms.append((time.perf_counter() - t0) * 1000.0)
        payload = json.loads(proc.stdout.strip())
        rss_samples.append(float(payload["peak_rss_mb"]))

    arr = np.asarray(runs_ms, dtype=np.float64)
    return ColdStartMetrics(
        num_threads=num_threads,
        runs=runs,
        median_ms=float(np.median(arr)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        runs_ms=tuple(round(x, 2) for x in runs_ms),
        subprocess_peak_rss_mb_max=max(rss_samples),
    )


def _eval_retrieval(
    backend: OnnxEmbeddingBackend,
    dataset: RetrievalDataset,
    *,
    query_prompt: str,
    doc_prompt: str,
    batch_size: int,
    target_dim: int | None,
    l2_eps: float,
) -> RetrievalMetrics:
    corpus_emb = backend.encode(
        [d.text for d in dataset.corpus],
        prompt_name=doc_prompt,
        batch_size=batch_size,
        target_dim=target_dim,
    )
    query_emb = backend.encode(
        [q.query for q in dataset.queries],
        prompt_name=query_prompt,
        batch_size=batch_size,
        target_dim=target_dim,
    )
    return compute_retrieval_metrics(
        query_embeddings=query_emb,
        corpus_embeddings=corpus_emb,
        relevant_id_lists=[q.relevant_ids for q in dataset.queries],
        corpus_ids=[d.doc_id for d in dataset.corpus],
        cross_lingual_flags=[q.cross_lingual for q in dataset.queries],
        eps=l2_eps,
    )


def _select_latency_samples(suite: BenchmarkSuite, count: int) -> list[str]:
    pool = (
        [q.query for q in suite.iot_intents.queries[:20]]
        + [q.query for q in suite.cli_scripting.queries[:15]]
        + [q.query for q in suite.personal_rag.queries[:15]]
    )
    return [pool[i % len(pool)] for i in range(count)]


def run_onnx_benchmark(
    cfg: Tier1Config,
    *,
    model_dir: Path,
    experiment_id: str,
    target_dim: int | None = None,
    skip_cold_start: bool = False,
) -> dict[str, Any]:
    """Run full quality + latency + RSS + cold-start benchmark on an exported ONNX directory."""
    base = cfg.baseline
    suite = load_benchmark_suite(cfg.repo_root, base.datasets)

    print(
        f"[lite-lab/onnx-bench] Loading ONNX model from {model_dir} (threads=1)...",
        file=sys.stderr,
        flush=True,
    )
    backend = OnnxEmbeddingBackend(model_dir, num_threads=base.runtime.threads_single)
    effective_dim = target_dim if target_dim is not None else backend.embedding_dim

    samples = _select_latency_samples(suite, base.runtime.latency_sample_count)
    print("[lite-lab/onnx-bench] Measuring warm latency (1T, BS=1)...", file=sys.stderr, flush=True)
    lat_1t_bs1 = measure_warm_latency(
        lambda batch, bs: backend.encode(
            batch, prompt_name=base.model.prompts.query, batch_size=bs, target_dim=target_dim
        ),
        samples,
        num_threads=base.runtime.threads_single,
        warmup_runs=base.runtime.warmup_runs,
        batch_size=base.runtime.batch_size_interactive,
    )

    mt_threads = backend.set_num_threads(base.runtime.threads_multi)
    print(
        f"[lite-lab/onnx-bench] Measuring warm latency ({mt_threads}T, BS=1 & BS=32)...",
        file=sys.stderr,
        flush=True,
    )
    lat_mt_bs1 = measure_warm_latency(
        lambda batch, bs: backend.encode(
            batch, prompt_name=base.model.prompts.query, batch_size=bs, target_dim=target_dim
        ),
        samples,
        num_threads=mt_threads,
        warmup_runs=base.runtime.warmup_runs,
        batch_size=base.runtime.batch_size_interactive,
    )
    lat_mt_batch = measure_warm_latency(
        lambda batch, bs: backend.encode(
            batch, prompt_name=base.model.prompts.document, batch_size=bs, target_dim=target_dim
        ),
        samples,
        num_threads=mt_threads,
        warmup_runs=2,
        batch_size=base.runtime.batch_size_index,
    )

    eval_bs = base.runtime.batch_size_index
    print("[lite-lab/onnx-bench] Evaluating 4 domains...", file=sys.stderr, flush=True)
    iot_m = _eval_retrieval(
        backend,
        suite.iot_intents,
        query_prompt=base.model.prompts.query,
        doc_prompt=base.model.prompts.document,
        batch_size=eval_bs,
        target_dim=target_dim,
        l2_eps=base.model.l2_eps,
    )
    cli_m = _eval_retrieval(
        backend,
        suite.cli_scripting,
        query_prompt=base.model.prompts.query,
        doc_prompt=base.model.prompts.document,
        batch_size=eval_bs,
        target_dim=target_dim,
        l2_eps=base.model.l2_eps,
    )
    rag_m = _eval_retrieval(
        backend,
        suite.personal_rag,
        query_prompt=base.model.prompts.query,
        doc_prompt=base.model.prompts.document,
        batch_size=eval_bs,
        target_dim=target_dim,
        l2_eps=base.model.l2_eps,
    )
    emb_a = backend.encode(
        [p.text_a for p in suite.sts_sanity.pairs],
        prompt_name=base.model.prompts.sts,
        batch_size=eval_bs,
        target_dim=target_dim,
    )
    emb_b = backend.encode(
        [p.text_b for p in suite.sts_sanity.pairs],
        prompt_name=base.model.prompts.sts,
        batch_size=eval_bs,
        target_dim=target_dim,
    )
    sts_m = compute_sts_metrics(
        emb_a,
        emb_b,
        [p.score for p in suite.sts_sanity.pairs],
        lang_pairs=[p.lang_pair for p in suite.sts_sanity.pairs],
        eps=base.model.l2_eps,
    )

    eval_rss_mb = read_process_peak_rss_mb()

    cold_dict: dict[str, Any] | None = None
    if not skip_cold_start:
        print("[lite-lab/onnx-bench] Measuring OS cold-start (1T)...", file=sys.stderr, flush=True)
        cold = _measure_onnx_cold_start(
            model_dir,
            num_threads=base.runtime.threads_single,
            runs=base.runtime.cold_start_runs,
            prompt_name=base.model.prompts.query,
            probe_text=suite.iot_intents.queries[0].query,
            target_dim=target_dim,
        )
        cold_dict = dataclasses.asdict(cold)

    composite = (iot_m.recall_at_1 + cli_m.ndcg_at_10 + rag_m.ndcg_at_10 + sts_m.spearman_rho) / 4.0
    mean_r5 = (iot_m.recall_at_5 + cli_m.recall_at_5 + rag_m.recall_at_5) / 3.0

    return {
        "experiment_id": experiment_id,
        "tier": cfg.tier,
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "seed": base.seed,
        "profile_id": base.runtime.profile_id,
        "environment": {
            "python": platform.python_version(),
            "onnxruntime": importlib.metadata.version("onnxruntime"),
            "logical_cpus": os.cpu_count() or 1,
        },
        "model": {
            "manifest": backend.manifest,
            "effective_dim": effective_dim,
            "bytes_per_vector_fp32": effective_dim * 4,
            "disk_size_bytes": backend.disk_bytes,
            "disk_size_mb": round(backend.disk_bytes / (1024.0 * 1024.0), 2),
        },
        "resources": {
            "eval_process_peak_rss_mb": round(eval_rss_mb, 2),
            "single_inference_peak_rss_mb": (
                round(float(cold_dict["subprocess_peak_rss_mb_max"]), 2)
                if cold_dict is not None
                else None
            ),
            "cold_start_1t": cold_dict,
            "warm_latency_1t_bs1": dataclasses.asdict(lat_1t_bs1),
            "warm_latency_mt_bs1": dataclasses.asdict(lat_mt_bs1),
            "warm_latency_mt_batch": dataclasses.asdict(lat_mt_batch),
        },
        "quality": {
            "iot_intents": dataclasses.asdict(iot_m),
            "cli_scripting": dataclasses.asdict(cli_m),
            "personal_rag": dataclasses.asdict(rag_m),
            "sts_sanity": dataclasses.asdict(sts_m),
            "mean_recall_at_5": round(mean_r5, 6),
            "composite_score": round(composite, 6),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark an exported ONNX embedding model.")
    parser.add_argument("--config", required=True, help="Path to configs/tier1_mrl_int8.yaml.")
    parser.add_argument("--model-dir", default=None, help="Override ONNX model directory.")
    parser.add_argument("--experiment-id", default="T1-ONNX-FP32", help="Experiment ID label.")
    parser.add_argument("--dim", type=int, default=None, help="Optional MRL target dimension.")
    parser.add_argument("--report-prefix", default=None, help="Override output file prefix.")
    parser.add_argument("--skip-cold-start", action="store_true")
    args = parser.parse_args()

    cfg = load_tier1_config(Path(args.config).resolve())
    model_dir = (
        Path(args.model_dir).resolve()
        if args.model_dir is not None
        else (cfg.repo_root / cfg.onnx_export.output_dir)
    )
    report = run_onnx_benchmark(
        cfg,
        model_dir=model_dir,
        experiment_id=args.experiment_id,
        target_dim=args.dim,
        skip_cold_start=args.skip_cold_start,
    )

    artifacts_dir = cfg.repo_root / cfg.output.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.report_prefix or cfg.output.onnx_fp32_report_prefix
    ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = artifacts_dir / f"{prefix}_{ts}.json"
    latest_file = artifacts_dir / f"{prefix}_latest.json"

    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_file.write_text(serialized, encoding="utf-8")
    latest_file.write_text(serialized, encoding="utf-8")

    print(f"[lite-lab/onnx-bench] Report saved to {out_file}", file=sys.stderr, flush=True)
    print(serialized, file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
