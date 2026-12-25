# Changelog

All notable changes to `lite-embedding-agent` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - 2026-12-25

### Added
- **External Public MTEB v2 / BEIR / MASSIVE / MTEB(por) Benchmark (`configs/public_mteb_benchmark.yaml`):**
  - Reproducible zero-contamination external evaluation suite (`lab/src/lite_lab/eval/mteb_runner.py`, `public_resource_profiler.py`, `scripts/summarize_mteb.py`) covering **12 official MTEB v2 tasks (14 subsets, `Tatoeba` excluded)** against **9 real-world market baselines** (`embeddinggemma-300m`, `multilingual-e5-small`, `granite-embedding-107m-multilingual`, `paraphrase-multilingual-MiniLM-L12-v2`, `bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `snowflake-arctic-embed-xs`, `potion-multilingual-128M`, `static-similarity-mrl-multilingual-v1`).
  - Unified local 1-thread (`BS=1`) CPU resource profiling (active runtime disk footprint, isolated `VmHWM` Peak RSS, pure offline cold-start median, warm `p50`/`p95`).
  - Publication-grade Pareto Frontier vector chart (`docs/assets/mteb_public_pareto.svg`) and full per-task tables in `BENCHMARK.md §6`, `README.md`, and `docs/paper/technical_report.md`.
  - Key external results: **`lite-embed-core-v1 (240.4 MiB)`** retains **`97.98%`** of `embeddinggemma-300m` (`77.27` vs `78.86`); **`lite-embed-edge-v1 (17.2 MiB, 34.7 MiB RAM)`** achieves **`64.55` Overall-14 / `69.37` PT / `72.80` Short-7**, outperforming its own `470 MiB` initialization backbone (`multilingual-e5-small`) on 7 of 14 subsets and `Short-7` (`72.80` vs `72.31`) at `27×` smaller disk and `28×` less RAM.
- **Zero-Friction CLI Ergonomics (`v0.2-A`, `runtime/core-rs/`):**
  - Added `lite-embed pull <alias|owner/repo[:subdir]>` (`edge-int4`, `edge-int8`, `edge-fp32`, `core-int4`, `core-int8`) with pure-Rust HTTPS (`ureq` + `rustls`), atomic `.part` writes, local XDG cache (`~/.cache/lite-embed/`), and mandatory `model_manifest.json` SHA-256 verification.
  - Added `--with-ort` / `--ort-only` bootstrapper fetching official Microsoft ONNX Runtime (`v1.32.0`) archives with pinned SHA-256 verification, plus 6-layer `libonnxruntime` auto-discovery (managed cache, executable dir, `VIRTUAL_ENV`/`CONDA_PREFIX`, OS system dirs).
  - Added `lite-embed models` registry inspection and `--model <alias>` support across `encode`, `index`, `query`, `route`, and `bench` (preserving backward-compatible `--model-dir`).
- **OpenAI-Compatible Local HTTP Server (`v0.2-B`, `runtime/core-rs/src/server.rs`):**
  - Added `lite-embed serve` (`tiny_http` synchronous HTTP/1.1, zero Tokio/Hyper, `+0.3 MiB` stripped binary -> `6.8 MiB`) exposing `POST /v1/embeddings` (`float` & IEEE-754 little-endian `base64`, dynamic MRL `dimensions`, exact tokenizer `usage.prompt_tokens`), `GET /v1/models`, and `GET /health`.
  - Defensive production controls: `--max-body-bytes` (`413`), `--max-batch-size` (`400`), optional Bearer `--api-key` / `LITE_EMBED_API_KEY` (`401`), and opt-in `--cors`.
  - Audited inside a **`64 MB` hard-cap zero-swap Docker container (`0.5 vCPU`)** serving `edge-int4`: **`41.70 MiB` `cgroup memory.peak`** (`15.90 ms` HTTP `p50` at `BS=1`), **`51.34 MiB`** under `BS=8` burst, and **`1.00000000`** CLI ↔ HTTP parity (`max_abs_diff = 6e-8`).
- **Native Zero-PyTorch Python SDK (`v0.2-C`, `runtime/py-lite-embed/`):**
  - Added Rust PyO3 (`abi3-py39`, Python `3.9–3.14`, `dependencies = []`) extension module exposing `LiteEmbedder.from_pretrained`, `from_dir`, `encode` (`f32`/`i8`/`bits`), `similarity`, `route`, `pull_model`, `pull_ort_runtime`, and `list_models` with GIL release (`py.allow_threads`).
  - Verified **100-probe bit-exact parity (`i8 max_abs_diff == 0`, `min_cos >= 0.9999999`)** against Rust CLI `lite-embed`.
  - Audited in pure Python `3.14.10` (zero PyTorch/NumPy/ORT wheel): **`75.89 MiB` Peak RSS** (`21.6×` less RAM than PyTorch FP32), **`110.67 ms` cold-start** (`71.5×` faster), and **`12.73 ms` warm `p50`**.
  - Added `python-sdk-pyo3` job to `.github/workflows/ci.yml` and 5-platform ABI3 wheel builds (`PyO3/maturin-action`) to `.github/workflows/release.yml`.
- **Fixed:**
  - Resolved CI `mypy --strict` `disallow_subclassing_any` failure in `lite_lab.eval.mteb_runner` when optional `[bench]` extra (`mteb`) is not installed.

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
