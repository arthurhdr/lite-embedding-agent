#!/usr/bin/env bash
set -euo pipefail

# Cross-compile lite-embed for aarch64-unknown-linux-gnu (Raspberry Pi 4/5) inside Docker.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_TAG="lite-embedding-agent/cross-aarch64:v1"
OUT_DIR="${REPO_ROOT}/artifacts/releases"
OUT_BIN="${OUT_DIR}/lite-embed-aarch64-unknown-linux-gnu"

mkdir -p "${OUT_DIR}"

echo "[cross-aarch64] Building cross-compilation image ${IMAGE_TAG}..." >&2
docker build -f "${REPO_ROOT}/scripts/Dockerfile.cross-aarch64" -t "${IMAGE_TAG}" "${REPO_ROOT}" >&2

CID="$(docker create "${IMAGE_TAG}")"
trap 'docker rm -f "${CID}" >/dev/null 2>&1 || true' EXIT

docker cp "${CID}:/build/core-rs/target/aarch64-unknown-linux-gnu/release/lite-embed" "${OUT_BIN}"
chmod +x "${OUT_BIN}"

echo "[cross-aarch64] Extracted ARM64 binary -> ${OUT_BIN}" >&2
ls -lh "${OUT_BIN}" >&2
file "${OUT_BIN}"
