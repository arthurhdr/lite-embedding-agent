#!/usr/bin/env bash
set -euo pipefail

# Constrained hardware benchmark runner via Docker cgroups (BENCHMARK.md Section 2)
# Profiles:
#   --tier 1 : PROF-T1-CONSTRAINED -> 1.0 vCPU, 512m RAM hard limit (no swap)
#   --tier 2 : PROF-T2-EDGE        -> 0.5 vCPU, 128m RAM hard limit (no swap)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_TAG="lite-embedding-agent/constrained:v1"

TIER=""
SELFTEST_OOM=0
REBUILD=0
CUSTOM_CMD=""

usage() {
  cat <<'EOF'
Usage: scripts/run_constrained_bench.sh --tier <1|2> [--selftest-oom] [--rebuild] [-- <command>]

Options:
  --tier <1|2>     Hardware profile:
                     1 = PROF-T1-CONSTRAINED (1.0 vCPU, 512MB RAM, no swap)
                     2 = PROF-T2-EDGE        (0.5 vCPU, 128MB RAM, no swap)
  --selftest-oom   Verify cgroups memory cap intentionally OOM-kills over-allocation (exit 137)
  --rebuild        Force rebuild of the constrained Docker image
  -- <command>     Command string to execute inside the constrained container
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier)
      TIER="${2:-}"
      shift 2
      ;;
    --selftest-oom)
      SELFTEST_OOM=1
      shift
      ;;
    --rebuild)
      REBUILD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      CUSTOM_CMD="$*"
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${TIER}" in
  1)
    PROFILE_ID="PROF-T1-CONSTRAINED"
    CPU_LIMIT="1.0"
    MEM_LIMIT="512m"
    OOM_PROBE_MB=640
    ;;
  2)
    PROFILE_ID="PROF-T2-EDGE"
    CPU_LIMIT="0.5"
    MEM_LIMIT="128m"
    OOM_PROBE_MB=192
    ;;
  *)
    echo "Error: --tier must be 1 or 2." >&2
    usage >&2
    exit 2
    ;;
esac

if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker CLI not found in PATH." >&2
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "Error: cannot connect to Docker daemon. Start dockerd or verify user permissions." >&2
  exit 1
fi

if [[ "${REBUILD}" -eq 1 ]] || ! docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
  echo "[constrained-bench] Building image ${IMAGE_TAG}..." >&2
  docker build -f "${REPO_ROOT}/scripts/Dockerfile.constrained" -t "${IMAGE_TAG}" "${REPO_ROOT}" >&2
fi

if [[ "${SELFTEST_OOM}" -eq 1 ]]; then
  echo "[constrained-bench] Running OOM self-test for ${PROFILE_ID} (CPU=${CPU_LIMIT}, RAM=${MEM_LIMIT}, probe=${OOM_PROBE_MB}MiB)..." >&2
  set +e
  docker run --rm \
    --cpus="${CPU_LIMIT}" \
    --memory="${MEM_LIMIT}" \
    --memory-swap="${MEM_LIMIT}" \
    --oom-kill-disable=false \
    --network=none \
    "${IMAGE_TAG}" \
    "python3 /usr/local/bin/oom_selftest.py --allocate-mb ${OOM_PROBE_MB}"
  EXIT_CODE=$?
  set -e

  if [[ "${EXIT_CODE}" -eq 137 ]]; then
    echo "[constrained-bench] PASS: Container was OOM-killed with exit code 137 as expected." >&2
    exit 0
  else
    echo "[constrained-bench] FAIL: Expected exit code 137 (OOM kill), got ${EXIT_CODE}." >&2
    exit 1
  fi
fi

if [[ -z "${CUSTOM_CMD}" ]]; then
  echo "Error: provide either --selftest-oom or -- <command>." >&2
  usage >&2
  exit 2
fi

echo "[constrained-bench] Executing under ${PROFILE_ID} (CPU=${CPU_LIMIT}, RAM=${MEM_LIMIT}, no swap)..." >&2
docker run --rm \
  --cpus="${CPU_LIMIT}" \
  --memory="${MEM_LIMIT}" \
  --memory-swap="${MEM_LIMIT}" \
  --oom-kill-disable=false \
  --network=none \
  -e "OMP_NUM_THREADS=1" \
  -e "OPENBLAS_NUM_THREADS=1" \
  -e "MKL_NUM_THREADS=1" \
  -e "TORCH_NUM_THREADS=1" \
  -v "${REPO_ROOT}:/workspace:ro" \
  -v "${REPO_ROOT}/artifacts:/workspace/artifacts:rw" \
  "${IMAGE_TAG}" \
  "${CUSTOM_CMD}"
