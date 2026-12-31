#!/usr/bin/env python3
"""Unified local CPU resource profiler (1 Thread, BS=1) for all MTEB benchmarked models.

Measures apples-to-apples on the exact same machine in isolated subprocesses:
  - Disk footprint (MiB)
  - Single-inference Peak RSS (VmHWM MiB)
  - OS Cold-Start latency (median ms across N runs)
  - Warm latency p50 / p95 (ms, 1 Thread, BS=1)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _read_cpu_metadata() -> dict[str, str]:
    """Read Linux CPU model name and cpufreq scaling governor (best-effort)."""
    cpu_model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                if val.strip():
                    cpu_model = val.strip()
                    break

    governor = "unknown"
    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.is_file():
        governor = gov_path.read_text(encoding="utf-8", errors="replace").strip() or "unknown"

    return {"cpu_model": cpu_model, "scaling_governor": governor}


def _summarize_latencies(values: list[float]) -> dict[str, float]:
    """Compute central tendency and dispersion metrics (ms) for timed runs."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "iqr_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    p25, p50, p75, p95 = np.percentile(arr, [25, 50, 75, 95])
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(std, 3),
        "iqr_ms": round(float(p75 - p25), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _read_cpu_freq_mhz() -> float:
    """Read current CPU0 frequency in MHz on Linux (best-effort)."""
    freq_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if freq_path.is_file():
        raw = freq_path.read_text(encoding="utf-8", errors="replace").strip()
        if raw.isdigit():
            return round(int(raw) / 1000.0, 1)
    return 0.0


def _stabilize_cpu_clock(duration_sec: float = 0.5) -> None:
    """Brief single-thread spin so dynamic frequency governors wake before Run 0."""
    t_end = time.perf_counter() + duration_sec
    vec = np.ones(4096, dtype=np.float64)
    acc = 0.0
    while time.perf_counter() < t_end:
        acc += float(np.dot(vec, vec))
    _ = acc


def _read_vmhwm_mb() -> float:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    return 0.0


def _model_runtime_disk_mb(path: Path, *, backend: str = "sentence_transformers") -> float:
    """Measure active runtime weights + tokenizer/config files (excluding duplicate formats)."""
    if path.is_file():
        return round(path.stat().st_size / (1024.0 * 1024.0), 3)

    excluded_dirs = {"onnx", "openvino", "coreml", ".git", "__pycache__"}
    excluded_suffixes: tuple[str, ...] = (
        ".h5",
        ".msgpack",
        ".ot",
        ".md",
        ".png",
        ".jpg",
        ".svg",
        ".pdf",
    )
    if backend != "onnx":
        excluded_suffixes = (*excluded_suffixes, ".onnx", ".onnx_data", ".onnx.data")
    excluded_prefixes = ("flax_model", "tf_model", "rust_model", ".")

    all_files: list[Path] = []
    for f in path.rglob("*"):
        if not f.is_file():
            continue
        rel_parts = f.relative_to(path).parts
        if any(part in excluded_dirs for part in rel_parts[:-1]):
            continue
        name = f.name
        if name.startswith(excluded_prefixes) or name.endswith(excluded_suffixes):
            continue
        all_files.append(f)

    # If safetensors weights exist, ignore duplicate PyTorch .bin weight copies
    has_safetensors = any(f.suffix == ".safetensors" for f in all_files)
    seen_inodes: set[tuple[int, int]] = set()
    total = 0
    for f in all_files:
        if has_safetensors and f.name.startswith("pytorch_model") and f.suffix == ".bin":
            continue
        st = f.stat()
        key = (st.st_dev, st.st_ino)
        if key not in seen_inodes:
            seen_inodes.add(key)
            total += st.st_size
    return round(total / (1024.0 * 1024.0), 2)


_HF_IGNORE_PATTERNS = [
    "onnx/*",
    "openvino/*",
    "coreml/*",
    "flax_model*",
    "tf_model*",
    "rust_model*",
    "*.h5",
    "*.msgpack",
    "*.ot",
    "*.onnx",
    "*.onnx_data",
    "*.onnx.data",
    "pytorch_model*.bin",
]


def _safe_snapshot_download(repo_id: str, *, token: str | None, local_files_only: bool) -> Path:
    from huggingface_hub import snapshot_download

    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            return Path(
                snapshot_download(
                    repo_id=repo_id,
                    token=token,
                    ignore_patterns=_HF_IGNORE_PATTERNS,
                    local_files_only=local_files_only,
                )
            )
        except Exception as exc:
            last_exc = exc
            if local_files_only or attempt == 3:
                raise
            time.sleep(attempt * 2)
    assert last_exc is not None
    raise last_exc


def _probe_single_model_worker(
    model_cfg: dict[str, Any],
    repo_root: Path,
    probe_texts: list[str],
    warmup_runs: int,
    latency_runs: int,
    *,
    cold_only: bool,
) -> dict[str, Any]:
    """Executed inside an isolated 1-thread subprocess."""
    backend = str(model_cfg["backend"])
    hf_token = os.environ.get("HF_TOKEN")
    t_load0 = time.perf_counter()

    if backend == "onnx":
        from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend

        mdir = (repo_root / str(model_cfg["model_path"])).resolve()
        target_dim = int(model_cfg.get("target_dim", 0)) or None
        be = OnnxEmbeddingBackend(mdir, num_threads=1)
        disk_mb = _model_runtime_disk_mb(mdir, backend="onnx")
        eff_dim = target_dim if target_dim is not None else be.embedding_dim

        def _enc(txt: str) -> Any:
            return be.encode([txt], prompt_name="query", batch_size=1, target_dim=target_dim)

    elif backend == "gguf_llama_cpp":
        from lite_lab.eval.gguf_backend import GgufEmbeddingBackend

        gpath = (repo_root / str(model_cfg["model_path"])).resolve()
        tok_rel = model_cfg.get("tokenizer_path")
        tok_path = (repo_root / str(tok_rel)).resolve() if tok_rel else None
        target_dim = int(model_cfg.get("target_dim", 0)) or None
        gguf_be = GgufEmbeddingBackend(
            gpath,
            tokenizer_path=tok_path,
            num_threads=1,
            max_seq_length=int(model_cfg.get("max_seq_length", 256)),
            context_size=512,
        )
        disk_mb = round(gpath.stat().st_size / (1024.0 * 1024.0), 2)
        eff_dim = target_dim if target_dim is not None else gguf_be.embedding_dim

        def _enc(txt: str) -> Any:
            return gguf_be.encode([txt], prompt_name="query", batch_size=1, target_dim=target_dim)

    elif backend == "mcu":
        from lite_lab.mcu.model import IntegerMcuSimulator, unpack_weights_from_binary

        bpath = (repo_root / str(model_cfg["model_path"])).resolve()
        w = unpack_weights_from_binary(bpath.read_bytes())
        sim = IntegerMcuSimulator(w)
        disk_mb = _model_runtime_disk_mb(bpath, backend="mcu")
        eff_dim = w.embedding_dim

        def _enc(txt: str) -> Any:
            return sim.encode_i8(txt)

    elif backend == "model2vec":
        from model2vec import StaticModel

        mid = str(model_cfg["model_id"])
        snap = _safe_snapshot_download(mid, token=hf_token, local_files_only=cold_only)
        sm: Any = StaticModel.from_pretrained(str(snap))
        disk_mb = _model_runtime_disk_mb(snap, backend="model2vec")
        eff_dim = int(sm.dim)

        def _enc(txt: str) -> Any:
            return sm.encode([txt])

    elif backend == "sentence_transformers":
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(1)
        mid = str(model_cfg["model_id"])
        snap = _safe_snapshot_download(mid, token=hf_token, local_files_only=cold_only)
        st_m: Any = SentenceTransformer(str(snap), device="cpu")
        with contextlib.suppress(AttributeError):
            st_m.max_seq_length = int(model_cfg.get("max_seq_length", 256))
        st_m.eval()
        disk_mb = _model_runtime_disk_mb(snap, backend="sentence_transformers")
        eff_dim = int(st_m.get_sentence_embedding_dimension() or 384)
        pfx = str((model_cfg.get("prompts") or {}).get("query", ""))

        def _enc(txt: str) -> Any:
            with torch.inference_mode():
                return st_m.encode(
                    [f"{pfx}{txt}"],
                    batch_size=1,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )

    else:
        raise ValueError(f"Unsupported backend: {backend}")

    gguf_server: Any = locals().get("gguf_be")
    try:
        _ = _enc(probe_texts[0])
        cold_ms = (time.perf_counter() - t_load0) * 1000.0
        rss_mb = (
            float(gguf_server.read_server_vmhwm_mb())
            if gguf_server is not None
            else _read_vmhwm_mb()
        )

        if cold_only:
            return {
                "disk_mb": disk_mb,
                "dim": eff_dim,
                "cold_ms": round(cold_ms, 2),
                "peak_rss_mb": rss_mb,
            }

        _stabilize_cpu_clock(0.8)
        for i in range(warmup_runs):
            _ = _enc(probe_texts[i % len(probe_texts)])

        lat_ms: list[float] = []
        by_probe: dict[int, list[float]] = {idx: [] for idx in range(len(probe_texts))}
        for i in range(latency_runs):
            p_idx = i % len(probe_texts)
            t0 = time.perf_counter()
            _ = _enc(probe_texts[p_idx])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            lat_ms.append(dt_ms)
            by_probe[p_idx].append(dt_ms)

        # Fixed-prompt micro-probe (probe_texts[0]) to isolate kernel noise from prompt length
        fixed_runs = max(min(latency_runs, 20), 5)
        for _ in range(2):
            _ = _enc(probe_texts[0])
        fixed_ms: list[float] = []
        for _ in range(fixed_runs):
            t0 = time.perf_counter()
            _ = _enc(probe_texts[0])
            fixed_ms.append((time.perf_counter() - t0) * 1000.0)

        mixed_stats = _summarize_latencies(lat_ms)
        fixed_stats = _summarize_latencies(fixed_ms)
        probe_breakdown: list[dict[str, Any]] = []
        for p_idx, p_vals in by_probe.items():
            if not p_vals:
                continue
            p_stats = _summarize_latencies(p_vals)
            probe_breakdown.append(
                {
                    "probe_index": p_idx,
                    "text_chars": len(probe_texts[p_idx]),
                    "runs": len(p_vals),
                    **p_stats,
                }
            )

        final_rss = (
            float(gguf_server.read_server_vmhwm_mb())
            if gguf_server is not None
            else _read_vmhwm_mb()
        )
        return {
            "disk_mb": disk_mb,
            "dim": eff_dim,
            "cold_ms": round(cold_ms, 2),
            "peak_rss_mb": final_rss,
            "warm_runs": latency_runs,
            "warm_p50_ms": mixed_stats["p50_ms"],
            "warm_p95_ms": mixed_stats["p95_ms"],
            "warm_mean_ms": mixed_stats["mean_ms"],
            "warm_std_ms": mixed_stats["std_ms"],
            "warm_iqr_ms": mixed_stats["iqr_ms"],
            "warm_min_ms": mixed_stats["min_ms"],
            "warm_max_ms": mixed_stats["max_ms"],
            "warm_by_probe": probe_breakdown,
            "warm_fixed_probe0": {"runs": fixed_runs, **fixed_stats},
            "cpu_freq_mhz": _read_cpu_freq_mhz(),
        }
    finally:
        if gguf_server is not None:
            gguf_server.close()


def profile_all_models(
    config_path: Path,
    *,
    only_models: list[str] | None = None,
    out_path_override: Path | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repo_root = config_path.resolve().parents[1]
    rcfg = cfg["resource_profiling"]
    out_dir = repo_root / str(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_path_override or (out_dir / "resource_profiles_local_1t.json")

    existing: dict[str, Any] = {}
    if out_file.is_file():
        existing = json.loads(out_file.read_text(encoding="utf-8")).get("models", {})

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if not env.get("HF_TOKEN") and (repo_root / ".env").is_file():
        for line in (repo_root / ".env").read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HF_TOKEN="):
                env["HF_TOKEN"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

    cpu_meta = _read_cpu_metadata()
    _stabilize_cpu_clock(0.5)

    for m_cfg in cfg["models"]:
        slug = str(m_cfg["slug"])
        if only_models is not None and slug not in only_models:
            continue
        print(f"[resource_profiler] Profiling {slug} (1T, BS=1)...", file=sys.stderr, flush=True)

        # Warm + full latency run (also downloads HF cache on first run)
        cmd_warm = [
            sys.executable,
            "-m",
            "lite_lab.eval.public_resource_profiler",
            "--worker",
            "--config",
            str(config_path),
            "--slug",
            slug,
        ]
        proc_w = subprocess.run(cmd_warm, env=env, capture_output=True, text=True, check=True)
        warm_res = json.loads(proc_w.stdout.strip().splitlines()[-1])

        # Cold-start runs (N isolated subprocesses after HF weights are cached on disk)
        cold_runs: list[float] = []
        rss_runs: list[float] = [float(warm_res["peak_rss_mb"])]
        for _ in range(int(rcfg["cold_start_runs"])):
            t0 = time.perf_counter()
            proc_c = subprocess.run(
                cmd_warm + ["--cold-only"], env=env, capture_output=True, text=True, check=True
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            c_res = json.loads(proc_c.stdout.strip().splitlines()[-1])
            cold_runs.append(round(wall_ms, 2))
            rss_runs.append(float(c_res["peak_rss_mb"]))

        existing[slug] = {
            "display_name": str(m_cfg["display_name"]),
            "backend": str(m_cfg["backend"]),
            "license": str(m_cfg.get("license", "")),
            "disk_mb": warm_res["disk_mb"],
            "dim": warm_res["dim"],
            "peak_rss_mb": round(max(rss_runs), 2),
            "cold_start_median_ms": round(float(np.median(cold_runs)), 2),
            "cold_start_runs_ms": cold_runs,
            "warm_runs": warm_res["warm_runs"],
            "warm_p50_ms": warm_res["warm_p50_ms"],
            "warm_p95_ms": warm_res["warm_p95_ms"],
            "warm_mean_ms": warm_res["warm_mean_ms"],
            "warm_std_ms": warm_res["warm_std_ms"],
            "warm_iqr_ms": warm_res["warm_iqr_ms"],
            "warm_min_ms": warm_res["warm_min_ms"],
            "warm_max_ms": warm_res["warm_max_ms"],
            "warm_fixed_probe0": warm_res["warm_fixed_probe0"],
            "warm_by_probe": warm_res["warm_by_probe"],
            "cpu_freq_mhz": warm_res.get("cpu_freq_mhz", 0.0),
        }
        print(
            f"[resource_profiler] -> {slug}: disk={existing[slug]['disk_mb']} MiB | "
            f"RSS={existing[slug]['peak_rss_mb']} MiB | "
            f"cold={existing[slug]['cold_start_median_ms']} ms | "
            f"p50={existing[slug]['warm_p50_ms']} ms "
            f"(mean={existing[slug]['warm_mean_ms']}±{existing[slug]['warm_std_ms']} ms, "
            f"min-max={existing[slug]['warm_min_ms']}-{existing[slug]['warm_max_ms']} ms, "
            f"fixed0={existing[slug]['warm_fixed_probe0']['p50_ms']}"
            f"±{existing[slug]['warm_fixed_probe0']['std_ms']} ms)",
            file=sys.stderr,
            flush=True,
        )
        payload = {
            "timestamp_utc": datetime.now(tz=UTC).isoformat(),
            "threads": 1,
            "batch_size": 1,
            "warmup_runs": int(rcfg["warmup_runs"]),
            "latency_runs": int(rcfg["latency_runs"]),
            "num_probe_texts": len(rcfg["probe_texts"]),
            "cpu_model": cpu_meta["cpu_model"],
            "scaling_governor": cpu_meta["scaling_governor"],
            "models": existing,
        }
        out_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return {"out_file": str(out_file), "models": existing}


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified 1T BS=1 CPU resource profiler.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--slug", default=None)
    parser.add_argument("--cold-only", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    if args.worker:
        cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        repo_root = cfg_path.parents[1]
        m_cfg = next(m for m in cfg["models"] if m["slug"] == args.slug)
        rcfg = cfg["resource_profiling"]
        res = _probe_single_model_worker(
            m_cfg,
            repo_root,
            list(rcfg["probe_texts"]),
            int(rcfg["warmup_runs"]),
            int(rcfg["latency_runs"]),
            cold_only=args.cold_only,
        )
        print(json.dumps(res))
        return 0

    summary = profile_all_models(cfg_path, only_models=args.models)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
