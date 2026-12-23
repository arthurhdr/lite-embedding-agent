#!/usr/bin/env bash
set -euo pipefail

# Benchmark the zero-Python Rust `lite-embed` binary under strict Docker cgroups limits.
# Supports arbitrary hard RAM caps (e.g., --memory 256m or --memory 512m) with zero swap.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_TAG="lite-embedding-agent/rust-runtime:v1"

MEM_LIMIT="512m"
CPU_LIMIT="1.0"
MODEL_SUBDIR="artifacts/models/embeddinggemma_int4"
DIM="256"
REBUILD=0
WARMUP="10"
RUNS="30"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --memory) MEM_LIMIT="$2"; shift 2 ;;
    --cpus) CPU_LIMIT="$2"; shift 2 ;;
    --model-dir) MODEL_SUBDIR="$2"; shift 2 ;;
    --dim) DIM="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --rebuild) REBUILD=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

ORT_LIB="$(find "${REPO_ROOT}/lab/.venv" -name "libonnxruntime.so.*" ! -name "*providers*" | head -n 1)"
if [[ -z "${ORT_LIB}" || ! -f "${ORT_LIB}" ]]; then
  echo "Error: libonnxruntime.so not found inside lab/.venv" >&2
  exit 1
fi

if [[ "${REBUILD}" -eq 1 ]] || ! docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
  echo "[rust-bench] Building zero-Python Rust runtime image ${IMAGE_TAG}..." >&2
  docker build -f "${REPO_ROOT}/scripts/Dockerfile.rust-constrained" -t "${IMAGE_TAG}" "${REPO_ROOT}" >&2
fi

echo "[rust-bench] Running lite-embed bench (CPU=${CPU_LIMIT}, RAM=${MEM_LIMIT}, no swap, model=${MODEL_SUBDIR})..." >&2
docker run --rm \
  --cpus="${CPU_LIMIT}" \
  --memory="${MEM_LIMIT}" \
  --memory-swap="${MEM_LIMIT}" \
  --oom-kill-disable=false \
  --network=none \
  -e "OMP_NUM_THREADS=1" \
  -e "OPENBLAS_NUM_THREADS=1" \
  -e "MKL_NUM_THREADS=1" \
  -e "ORT_DYLIB_PATH=/opt/ort/libonnxruntime.so" \
  -v "${ORT_LIB}:/opt/ort/libonnxruntime.so:ro" \
  -v "${REPO_ROOT}/${MODEL_SUBDIR}:/model:ro" \
  "${IMAGE_TAG}" \
  bench --model-dir /model --dim "${DIM}" --threads 1 --warmup "${WARMUP}" --runs "${RUNS}"
