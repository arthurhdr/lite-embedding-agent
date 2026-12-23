"""Reproducible Hugging Face snapshot downloader for the configured baseline model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from lite_lab.baseline.gemma_loader import resolve_hf_snapshot_disk_bytes
from lite_lab.config import load_baseline_config, load_hf_token


def main() -> int:
    parser = argparse.ArgumentParser(description="Download configured Hugging Face model snapshot.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_baseline_config(Path(args.config).resolve())
    token = load_hf_token(cfg.repo_root)
    print(
        f"[lite-lab] Downloading snapshot for {cfg.model.model_id}...",
        file=sys.stderr,
        flush=True,
    )
    local_dir = snapshot_download(repo_id=cfg.model.model_id, token=token)
    total_bytes, _ = resolve_hf_snapshot_disk_bytes(cfg.model.model_id)
    size_mb = total_bytes / (1024.0 * 1024.0)
    print(
        f"[lite-lab] Snapshot ready at {local_dir} ({size_mb:.2f} MiB)",
        file=sys.stderr,
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
