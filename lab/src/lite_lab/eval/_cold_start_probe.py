"""Isolated subprocess probe for OS-level Cold-Start Latency and Peak RSS measurement."""

from __future__ import annotations

import argparse
import json
import sys

from lite_lab.baseline.gemma_loader import EmbeddingGemmaBaseline, set_global_determinism
from lite_lab.config import load_baseline_config, load_hf_token
from lite_lab.eval.profiler import read_process_peak_rss_mb


def main() -> int:
    parser = argparse.ArgumentParser(description="Single cold-start embedding probe.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads.")
    parser.add_argument("--text", required=True, help="Input text to embed.")
    args = parser.parse_args()

    cfg = load_baseline_config(args.config)
    set_global_determinism(cfg.seed)
    token = load_hf_token(cfg.repo_root)

    model = EmbeddingGemmaBaseline(cfg.model, hf_token=token, num_threads=args.threads)
    vec = model.encode([args.text], prompt_name=cfg.model.prompts.query, batch_size=1)
    peak_rss_mb = read_process_peak_rss_mb()

    result = {
        "embedding_dim": int(vec.shape[1]),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }
    print(json.dumps(result), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
