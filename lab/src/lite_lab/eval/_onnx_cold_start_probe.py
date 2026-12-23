"""Isolated subprocess probe for OS-level Cold-Start Latency and Peak RSS of ONNX models."""

from __future__ import annotations

import argparse
import json
import sys

from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend
from lite_lab.eval.profiler import read_process_peak_rss_mb


def main() -> int:
    parser = argparse.ArgumentParser(description="Single cold-start ONNX embedding probe.")
    parser.add_argument("--model-dir", required=True, help="Exported ONNX model directory.")
    parser.add_argument("--threads", type=int, default=1, help="ORT intra-op CPU threads.")
    parser.add_argument("--prompt", default="query", help="Prompt key.")
    parser.add_argument("--text", required=True, help="Input text to embed.")
    parser.add_argument("--dim", type=int, default=None, help="Optional MRL target dimension.")
    args = parser.parse_args()

    backend = OnnxEmbeddingBackend(args.model_dir, num_threads=args.threads)
    vec = backend.encode([args.text], prompt_name=args.prompt, batch_size=1, target_dim=args.dim)
    peak_rss_mb = read_process_peak_rss_mb()

    payload = {
        "embedding_dim": int(vec.shape[1]),
        "peak_rss_mb": round(peak_rss_mb, 2),
    }
    print(json.dumps(payload), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
