#!/usr/bin/env python3
"""Minimal zero-PyTorch ONNX Runtime probe for Docker cgroups PROF-T1-CONSTRAINED benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def read_vmhwm_mb() -> float:
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            return float(line.split()[1]) / 1024.0
    return 0.0


def read_cgroup_peak_mb() -> float | None:
    for p in (Path("/sys/fs/cgroup/memory.peak"), Path("/sys/fs/cgroup/memory.current")):
        if p.is_file():
            try:
                return float(p.read_text(encoding="utf-8").strip()) / (1024.0 * 1024.0)
            except Exception:
                continue
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Constrained ORT 1T BS=1 latency & RSS probe.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()

    t_start = time.perf_counter()
    model_dir = Path(args.model_dir)
    manifest = json.loads((model_dir / "model_manifest.json").read_text(encoding="utf-8"))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        str(model_dir / manifest["model_file"]),
        sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    max_len = int(manifest["max_seq_length"])

    samples = [
        "task: search result | query: apagar as luzes do escritório",
        "task: search result | query: verificar consumo anormal de energia na cozinha",
        "task: search result | query: find the twenty largest subdirectories inside /var",
        "task: search result | query: filtrar logs recentes do systemd com erro de permissão",
        "task: search result | query: por que re-normalizar em L2 após truncamento Matryoshka?",
    ]

    # First inference completes cold-start
    enc0 = tok.encode(samples[0])
    out0 = sess.run(
        ["sentence_embedding"],
        {
            "input_ids": np.array([enc0.ids[:max_len]], dtype=np.int64),
            "attention_mask": np.array([enc0.attention_mask[:max_len]], dtype=np.int64),
        },
    )[0]
    cold_start_ms = (time.perf_counter() - t_start) * 1000.0

    # Warm-up (discarded)
    for i in range(args.warmup):
        enc = tok.encode(samples[i % len(samples)])
        sess.run(
            ["sentence_embedding"],
            {
                "input_ids": np.array([enc.ids[:max_len]], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask[:max_len]], dtype=np.int64),
            },
        )

    # Measured BS=1 warm runs
    lat_ms: list[float] = []
    for i in range(args.runs):
        text = samples[i % len(samples)]
        t0 = time.perf_counter()
        enc = tok.encode(text)
        sess.run(
            ["sentence_embedding"],
            {
                "input_ids": np.array([enc.ids[:max_len]], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask[:max_len]], dtype=np.int64),
            },
        )
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat_ms, dtype=np.float64)
    result = {
        "model_id": manifest["model_id"],
        "quantization": manifest["quantization"],
        "disk_mb": manifest["total_disk_mb"],
        "output_dim": int(out0.shape[1]),
        "cold_start_ms": round(cold_start_ms, 2),
        "warm_p50_ms": round(float(np.percentile(arr, 50)), 2),
        "warm_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "warm_mean_ms": round(float(np.mean(arr)), 2),
        "peak_rss_vmhwm_mb": round(read_vmhwm_mb(), 2),
        "cgroup_memory_peak_mb": (
            round(cg, 2) if (cg := read_cgroup_peak_mb()) is not None else None
        ),
    }
    print(json.dumps(result), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
