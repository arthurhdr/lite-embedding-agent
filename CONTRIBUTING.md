# Contributing to `lite-embedding-agent`

Thank you for your interest in contributing! This repository follows a strict scientific-engineering workflow designed to prevent silent numerical regressions in embedded ML models.

## Core Principles

1. **No Unverified Optimizations:** Every model export, quantization, or runtime change must pass the 100-probe numerical parity audit (`scripts/verify_parity.py` for Tiers 1–2; `make test-san` `Max Abs Diff == 0` for Tier 3).
2. **One Variable at a Time:** Isolate experimental changes in `configs/*.yaml` and log both positive and negative results in `BENCHMARK.md`.
3. **Zero Bloat in Production Runtimes:**
   - `runtime/core-rs/` (Rust): `#![forbid(unsafe_code)]`, no `.unwrap()` / `.expect()` / `panic!` in library code, zero Python runtime dependencies.
   - `runtime/mcu-esp32/` (C11): `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow`, zero dynamic heap (`malloc`/`free`) and zero FPU (`libm`) in inference.
4. **Never Commit Heavy Weights or Secrets:** Model binaries (`.onnx`, `.pt`, `.bin`, `.npz`) stay in `artifacts/` (gitignored) and are tracked via immutable `model_manifest.json` SHA256 files.

## Local Quality Checks (Required Before Opening a PR)

```bash
# 1. Python Lab (uv)
cd lab
uv run ruff check src tests ../scripts/verify_parity.py
uv run ruff format --check src tests ../scripts/verify_parity.py
uv run mypy --strict src
uv run pytest -v

# 2. Rust Universal Runtime
cd ../runtime/core-rs
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test

# 3. Static C11 MCU Runtime (GCC + Clang with ASan/UBSan)
cd ../mcu-esp32
make test-ci
```

## Hardware Benchmark Reports

If you run `lite-embed bench` or `esp32_iot_router` on physical edge hardware (Raspberry Pi Zero 2 W / 4 / 5, Orange Pi, Jetson, ESP32-S3, ESP32-C3, old laptops), please open a **Hardware Benchmark Report** issue with your exact JSON output and CPU/SoC specs!
