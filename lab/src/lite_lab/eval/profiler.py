"""OS-level memory (Peak RSS), warm latency, and cold-start profiling utilities."""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LatencyMetrics:
    num_threads: int
    batch_size: int
    warmup_runs: int
    measured_runs: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    throughput_texts_per_sec: float


@dataclass(frozen=True)
class ColdStartMetrics:
    num_threads: int
    runs: int
    median_ms: float
    min_ms: float
    max_ms: float
    runs_ms: tuple[float, ...]
    subprocess_peak_rss_mb_max: float


def read_process_peak_rss_mb() -> float:
    """Read OS-level peak physical RAM (Peak RSS / VmHWM) in MiB."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0  # KiB -> MiB

    # Fallback: ru_maxrss (KiB on Linux, bytes on macOS)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return float(ru.ru_maxrss) / (1024.0 * 1024.0)
    return float(ru.ru_maxrss) / 1024.0


def measure_warm_latency(
    encode_fn: Callable[[list[str], int], NDArray[np.float32]],
    sample_texts: list[str],
    *,
    num_threads: int,
    warmup_runs: int,
    batch_size: int,
) -> LatencyMetrics:
    """Measure steady-state warm latency after discarding warmup_runs inferences."""
    if not sample_texts:
        raise ValueError("sample_texts must be non-empty for latency profiling.")

    # Warm-up phase (discarded per BENCHMARK.md Section 4.1)
    for idx in range(warmup_runs):
        text = sample_texts[idx % len(sample_texts)]
        _ = encode_fn([text], 1)

    latencies_ms: list[float] = []
    if batch_size == 1:
        for text in sample_texts:
            t0 = time.perf_counter()
            _ = encode_fn([text], 1)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_texts = len(sample_texts)
    else:
        for start in range(0, len(sample_texts), batch_size):
            chunk = sample_texts[start : start + batch_size]
            t0 = time.perf_counter()
            _ = encode_fn(chunk, batch_size)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_texts = len(sample_texts)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    total_sec = float(np.sum(arr)) / 1000.0
    throughput = (total_texts / total_sec) if total_sec > 0.0 else 0.0

    return LatencyMetrics(
        num_threads=num_threads,
        batch_size=batch_size,
        warmup_runs=warmup_runs,
        measured_runs=len(latencies_ms),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        mean_ms=float(np.mean(arr)),
        throughput_texts_per_sec=throughput,
    )


def measure_cold_start_subprocess(
    config_path: Path,
    *,
    num_threads: int,
    runs: int,
    probe_text: str,
) -> ColdStartMetrics:
    """Measure true OS process cold-start (process spawn + model load + 1st vector)."""
    if runs <= 0:
        raise ValueError("cold_start_runs must be >= 1")

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(num_threads)
    env["OPENBLAS_NUM_THREADS"] = str(num_threads)
    env["MKL_NUM_THREADS"] = str(num_threads)
    env["TOKENIZERS_PARALLELISM"] = "false"

    runs_ms: list[float] = []
    peak_rss_samples: list[float] = []

    cmd = [
        sys.executable,
        "-m",
        "lite_lab.eval._cold_start_probe",
        "--config",
        str(config_path),
        "--threads",
        str(num_threads),
        "--text",
        probe_text,
    ]

    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        runs_ms.append(elapsed_ms)

        payload = json.loads(proc.stdout.strip())
        peak_rss_samples.append(float(payload["peak_rss_mb"]))

    arr = np.asarray(runs_ms, dtype=np.float64)
    return ColdStartMetrics(
        num_threads=num_threads,
        runs=runs,
        median_ms=float(np.median(arr)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        runs_ms=tuple(round(x, 2) for x in runs_ms),
        subprocess_peak_rss_mb_max=max(peak_rss_samples),
    )
