# Changelog

All notable changes to `lite-embedding-agent` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
and [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.3.0] - 2026-12-27

### Added
- **100% Apache-2.0 Flagship Tier 2 Model — `lite-embed-edge-v2` (ONNX + SentenceTransformers) & Dedicated [`lite-embed-edge-v2-GGUF`](https://huggingface.co/arthurhdr/lite-embed-edge-v2-GGUF) (`configs/tier2_distill_v5_edge_v2_ensemble_qat.yaml`, `lab/src/lite_lab/distillation/colab_train_edge_v2_ensemble.py`):**
  - **Adaptive Multi-Teacher Ensemble (100% Permissive):** Combined `BAAI/bge-m3` (`1024d`, MIT) + `Qwen/Qwen3-Embedding-0.6B` (`1024d`, Apache-2.0) with empirically calibrated domain weights (`0.35/0.65` Retrieval/BEIR/Sci/Code, `0.60/0.40` STS/NLI/Intent, `0.45/0.55` global `PCA-384`) over `1.0M` zero-contamination PT-BR/EN pairs (`Checkpoint A`: `FP32 MTEB-14 = 69.23`, internal `94.89%`).
  - **Cross-Encoder Hard-Negative Refinement + WiSE-FT (`0.80·A + 0.20·B`):** Mined & reranker-scored `165,858` `1+7` hard-negative groups (`hotchpotch/mmarco-hard-negatives-reranker-score` + ANN-mined PubMed/SciQ/StackExchange/IoT scored by Apache-2.0 `BAAI/bge-reranker-v2-m3`), merged via linear **WiSE-FT (`alpha = 0.80`)** — preserving isotropic global BEIR calibration while retaining hard-negative gains (`FP32 MTEB-14 = 69.38`, `BEIR-3 = 47.01`, `XL-2 = 87.82`).
  - **Pure Multi-Scale Block-32 INT4 QAT (`lab/src/lite_lab/compression/qat_int4.py`):** Zero-drift self-distillation (`FakeQuantBlock4BitSTE`, `block_size=32`) over `180k` balanced texts across all 4 Matryoshka scales (`[384, 256, 128, 64]`), empirically recovering `+0.21` MTEB-14 (`+1.01` `NanoMSMARCO_pt`, `+0.58` `XL-2`, `+0.74%` internal `128d`) over PTQ INT4.
  - **Pure Native `384d` `XLMRobertaModel` + Dual-Synced Pruned Tokenizer (`lab/src/lite_lab/tokenizer/spm_pruner.py`):** Removed custom `2_Dense` projection layer and added a pure-Python protobuf wire-format SentencePiece pruner generating bit-exact `tokenizer.json` (`16,384`) + `sentencepiece.bpe.model` (`16,382`, Fairseq offset synced) verified at **100% token-ID parity** across Python `tokenizers`, Rust `core-rs`, and C++ `llama.cpp`.
  - **Native GGUF Export & Audit Pipeline (`lab/src/lite_lab/exporters/export_tier2_gguf.py`):** Produces `F16` (`54.08 MiB`, `mean_cos = 0.9982`), `Q8_0` (`29.47 MiB`, `mean_cos = 0.9979`), **`Q4_K_M` (`22.22 MiB`, `mean_cos = 0.9945`)**, and `Q4_0` (`19.35 MiB`, `mean_cos = 0.9773`), audited live against ONNX FP32 via `llama-server --embedding` and published to dedicated repo [`arthurhdr/lite-embed-edge-v2-GGUF`](https://huggingface.co/arthurhdr/lite-embed-edge-v2-GGUF) (one-command `ollama pull hf.co/arthurhdr/lite-embed-edge-v2-GGUF:Q4_K_M`).
  - **External Public MTEB v2 (`12` tasks / `14` subsets, exact production artifacts):**
    - **`GGUF Q4_K_M (22.2 MiB)`:** **`68.97` Overall-14** — **beats full `470.0 MiB` `intfloat/multilingual-e5-small` (`68.78`) by `+0.19` at `21.2×` smaller disk size!** (`PT-6 = 71.70`, `XL-2 = 87.27`, `EN BEIR-3 = 46.09`, `Short-7 = 72.80`).
    - **`ONNX INT4 (18.6 MiB)`:** **`68.69` Overall-14 (`384d`) / `68.65` (`256d`) / `67.67` (`128d`, beats `218 MiB` `granite-107m`!) / `63.91` (`64d`, beats `476 MiB` `paraphrase-mMiniLM`!)** — `99.87%` of `470 MiB` `e5-small` in `25.2×` less disk (`NanoMSMARCO_pt = 54.88` [`+13.38` vs `edge-v1`!], `SciFact = 61.33`, `ArguAna = 50.01`).
    - **`ONNX INT8 (28.6 MiB)`:** **`68.49` Overall-14** at **`8.12 ms` warm `p50`** (`123 qps` on `1 vCPU`).
  - **Zero-Swap `64 MB` Docker & 4-Way Parity Audits:** `edge-v2-int4` (`18.62 MiB`) peaks at **`40.02 MiB` `cgroup memory.peak`**, **`94.1 ms` cold-start**, **`15.5 ms` p50** (`edge-v2-int8`: `49.33 MiB`, **`8.12 ms` p50**); Python ORT ↔ Rust `core-rs` 100-probe parity **`1.00000000` (`min 0.99999995`, `0/38,400` bit diffs, `i8 diff = 0`)**; internal 720-sample retention **`95.48%` FP32 / `94.70%` INT8 / `94.30%` INT4 (`256d: 94.46%`, `128d: 94.09%`)**.
  - Published [`arthurhdr/lite-embed-edge-v2`](https://huggingface.co/arthurhdr/lite-embed-edge-v2) (`int4/`, `int8/`, `fp32/` + root `SentenceTransformers` Safetensors) and [`arthurhdr/lite-embed-edge-v2-GGUF`](https://huggingface.co/arthurhdr/lite-embed-edge-v2-GGUF) to Hugging Face Hub and linked both into the official Collection.
- **Built-In Hub Registry Upgrade (`runtime/core-rs/src/hub.rs`):**
  - Updated default `edge-int4`, `edge-int8`, and `edge-fp32` aliases to point to Apache-2.0 `384d` `arthurhdr/lite-embed-edge-v2` (with explicit `edge-v2-int4` / `edge-v2-int8` pins), while preserving `edge-v1-int4` and `edge-v1-int8` for full backward reproducibility.

### Fixed
- **Release Workflow Linux Wheels (`.github/workflows/release.yml`):** Moved `manylinux: "2_28"` into `PyO3/maturin-action@v1`'s `with:` input so Linux `abi3-py39` wheels build inside the official manylinux Docker container instead of failing `glibc 2.34` audit on `ubuntu-24.04`.
- **Exporter Metadata Propagation (`lab/src/lite_lab/exporters/export_tier2_onnx.py`):** Dynamically propagates checkpoint `license`, `teacher_model_id`, `mrl_dims`, and output dimensionality into `model_manifest.json`.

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
