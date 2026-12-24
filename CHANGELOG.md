# Changelog

All notable changes to `lite-embedding-agent` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-24

Initial public foundational release covering all three hardware tiers (`lite-core`, `lite-edge`, `lite-mcu`), universal zero-Python Rust CLI (`lite-embed`), static zero-malloc C11 ESP32 runtime, bilingual PT-BR/EN benchmark suite (`720` samples), and Technical Report.

### Added
- **Baseline & Constrained Benchmark Harness (Phase 0–1):**
  - SHA256-locked bilingual PT-BR/EN evaluation suite (`data/benchmarks/`, 720 samples across `IOT-INTENT`, `CLI-SCRIPT`, `LOCAL-RAG`, `STS-CONTROL`).
  - Official `BASE-00` baseline for `google/embeddinggemma-300m` (`1210.8 MiB` disk, `1639.5 MiB` eval RSS, `7911.4 ms` cold-start, `128.3 ms` warm p50).
  - Hard-capped Docker `cgroups` zero-swap benchmark harnesses (`scripts/run_constrained_bench.sh`, `scripts/run_rust_constrained_bench.sh`) verified with OOM exit `137`.
- **Tier 1 (`lite-core`, Phase 2):**
  - MRL truncation curve (`512d`–`64d`), full-pipeline ONNX FP32 export (`opset 18`, external data `mmap`), INT8 Dynamic & INT4 b32 (`MatMulNBits + GatherBlockQuantized`) PTQ, and hybrid `1-bit Top-10 -> INT8` vector compression (`98.59%` composite retention, `240.4 MiB` disk).
- **Universal Rust Runtime `core-rs` & CLI `lite-embed` (Phase 3):**
  - Zero-Python Rust binary (`x86_64` `4.4 MiB`, `aarch64` `3.9 MiB`) with `#![forbid(unsafe_code)]` and strict `stdout=JSON` / `stderr=logs`.
  - Subcommands: `encode`, `index`, `query`, `route` (Unix pipe intent filter), and `bench`.
  - Bit-exact 100-probe parity (`mean_cos = 1.00000000`, `0` bit diffs) between Python ORT and Rust `core-rs`.
- **Tier 2 (`lite-edge`, Phase 4):**
  - BPE & Unigram vocabulary pruners (`262k -> 16k` BPE `0.84 MiB`; `250k -> 10,240` Unigram `0.63 MiB`, cutting Rust tokenizer cold-start from `1576 ms` to `11.0 ms` = `143x` faster).
  - High-scale 1,000,000-pair paired knowledge distillation (`T2-B v3`, Ridge Procrustes init + KL-Ranking + Cosine + Relational MSE + MRL `64d`/`128d`).
  - **`T2-RS-I4-128-V3`**: **`17.20 MiB`** on disk (`70.4x` smaller), **`34.71 MiB`** `cgroup peak` in `64 MB` hard-cap container (no swap), **`83.2 ms`** cold-start, **`15.7 ms`** p50, **`93.82%`** composite retention (**`98.07%`** Mean Recall@5 retention).
- **Tier 3 (`lite-mcu` / ESP32, Phase 5):**
  - Dictionary-free `FNV-1a` signed char 3/4-gram + word 1/2-gram (`2x` polarity weight) hasher + QAT INT8 Residual TinyMLP (`64 -> 192 -> 64`) with integer-only `isqrt_u64` L2 normalization.
  - Pure static C11 runtime (`runtime/mcu-esp32/`, `7.57 KB` `.text`, `1,400 B` static SRAM `arena_buf`, **`537 KB` Flash**, zero `malloc`/`free`, zero FPU, **`Max Abs Diff == 0`** bit-exact parity under GCC 16 & Clang ASan+UBSan).
  - Complete ESP-IDF smart-home semantic router example (`runtime/mcu-esp32/examples/esp32_iot_router/`).
- **Release Infrastructure, Visuals & Technical Report (Phase 6):**
  - Apache-2.0 / Gemma compliance notices (`LICENSE`, `NOTICE`, `MODEL_LICENSE_NOTICE.md`, `CITATION.cff`).
  - Multi-language CI/CD (`.github/workflows/ci.yml`) and 5-target cross-platform release workflow (`.github/workflows/release.yml`).
  - Reproducible Pareto Frontier charts (`scripts/plot_pareto.py`), Hugging Face Hub Model/Dataset Cards (`scripts/publish_hf.py`), and Research Technical Report (`docs/paper/`).
