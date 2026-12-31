# lite-embedding-agent

[![CI](https://github.com/arthurhdr/lite-embedding-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/arthurhdr/lite-embedding-agent/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/arthurhdr/lite-embedding-agent?include_prereleases&color=3fb950)](https://github.com/arthurhdr/lite-embedding-agent/releases)
[![Hugging Face Collection](https://img.shields.io/badge/HuggingFace-Collection%20v0.1-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/collections/arthurhdr/lite-embedding-agent-v01-6b2d5e4fd79da335e904b5d4)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Edge v2 Weights: Apache-2.0](https://img.shields.io/badge/Edge%20v2%20Weights-Apache--2.0-3fb950.svg)](MODEL_LICENSE_NOTICE.md)
[![GGUF: Ollama & llama.cpp](https://img.shields.io/badge/GGUF-Ollama%20%26%20llama.cpp-00e5ff.svg)](https://huggingface.co/arthurhdr/lite-embed-edge-v2-GGUF)
[![v1 Weights: Gemma Terms](https://img.shields.io/badge/v1%20Weights-Gemma%20Terms-orange.svg)](MODEL_LICENSE_NOTICE.md)

**Offline bilingual (PT-BR & EN) semantic embeddings engineered from `1.6 GB` down to `1.4 KB` SRAM — with zero Python at runtime, native ONNX (`18.6 MiB`) + GGUF (`22.2 MiB`), and a 100% Apache-2.0 flagship edge model that outperforms `470 MiB` `multilingual-e5-small`.**

`lite-embedding-agent` is an end-to-end **ML compression laboratory + production systems runtime** spanning three hardware tiers. Rather than stopping at GPU accuracy metrics, every artifact is validated under **hard-capped zero-swap Docker `cgroups`**, **100-probe 4-way numerical parity (PyTorch ↔ ONNX ↔ Rust ↔ GGUF `llama.cpp`)**, **external zero-contamination MTEB v2 benchmarks**, and **compiler sanitizers (`ASan`/`UBSan`)**:

| Tier | Artifact | License | Runtime | Disk / Flash | Peak RAM / SRAM | Cold-Start (`1T`) | Warm `p50` (`1T`) | Bytes / Vec | Internal Ret. | **MTEB v2 (14)** |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | `google/embeddinggemma-300m` | `Gemma` | Python PyTorch FP32 | `1,210.8 MiB` | `1,639.5 MiB` | `7,911.4 ms` | `128.3 ms` | `3,072 B` | `100.0%` | `78.86` |
| **Tier 1** | **[`lite-embed-core-v1`](https://huggingface.co/arthurhdr/lite-embed-core-v1)** (`INT4 256d`) | `Gemma` | Rust `core-rs` (`0` Py) | `240.4 MiB` | `356.3 MiB` (`512M` cap) | `1,496.6 ms` | `90.9 ms` | `256 B` (`12×`) | **`98.59%`** | **`77.27`** (`98.0%`) |
| **Tier 2 GGUF** ⭐ | **[`lite-embed-edge-v2-GGUF`](https://huggingface.co/arthurhdr/lite-embed-edge-v2-GGUF)** (`Q4_K_M 384d`) | **`Apache-2.0`** | **Ollama / `llama.cpp`** | **`22.2 MiB`** | `65.2 MiB` *(HTTP)* | `403.6 ms` *(srv: 146.5)* | `24.5 ms` *(Q4_0: 18.7)* | `384–64 B` | **`95.08%`** *(Q4_0: 95.2%)* | **`68.97`** *(128d: 68.05!)* |
| **Tier 2 ONNX** ⭐ | **[`lite-embed-edge-v2`](https://huggingface.co/arthurhdr/lite-embed-edge-v2)** (`INT4 384d`) | **`Apache-2.0`** | Rust `core-rs` (`0` Py) | **`18.6 MiB`** | **`40.0 MiB`** (`64M` cap!) | **`94.1 ms`** | **`15.5 ms`** | `384–64 B` | **`94.30%`** *(256d: 94.5%)* | **`68.69`** (`99.9%` e5!) |
| **Tier 2 Speed** | **[`lite-embed-edge-v2`](https://huggingface.co/arthurhdr/lite-embed-edge-v2)** (`INT8 384d`) | **`Apache-2.0`** | Rust `core-rs` (`0` Py) | `28.6 MiB` | `49.3 MiB` (`64M` cap!) | **`93.6 ms`** | **`8.1 ms`** | `384–64 B` | **`94.70%`** | **`68.49`** |
| **Tier 2 v1** | [`lite-embed-edge-v1`](https://huggingface.co/arthurhdr/lite-embed-edge-v1) (`INT4 128d`) | `MIT+Gemma` | Rust `core-rs` (`0` Py) | `17.2 MiB` | `34.7 MiB` (`64M` cap!) | `83.2 ms` | `15.7 ms` | `128 B` (`24×`) | `93.82%` | `64.55` |
| **Tier 3** | **[`lite-embed-mcu-v1`](https://huggingface.co/arthurhdr/lite-embed-mcu-v1)** (`T3-MCU-64`) | `Ap2+Gemma` | **Static C11 (`0` malloc)** | **`537 KB`** | **`1.4 KB` SRAM!** | `< 0.01 ms` | **`8.2 µs`** *(host)* | **`64 B / 8 B`** | `80.9%` *(IOT)* | **`49.22`** *(Short-7)* |

> **Full Research Technical Report:** Read [docs/paper/technical_report.md](docs/paper/technical_report.md) (or LaTeX source [docs/paper/lite_embedding_agent_v0_1.tex](docs/paper/lite_embedding_agent_v0_1.tex)) and the live measured [BENCHMARK.md](BENCHMARK.md).

---

## Pareto Frontier (RAM × Quality × Latency)

![Pareto Frontier: Peak RAM vs Quality Retention](docs/assets/pareto_ram_quality.svg)

![Cold-Start and Warm Latency Breakdown](docs/assets/coldstart_latency_breakdown.svg)

### Key Engineering Findings
1. **The Hidden 262k Tokenizer Wall:** Profiling `core-rs` revealed that **79–82% of cold-start (`1,184–1,576 ms`)** in Gemma 3 came solely from parsing its `33.5 MB` 262k-token `tokenizer.json` — not ONNX inference. Pruning Tier 2's Unigram vocabulary to `10,240` PT-BR/EN/CLI tokens (`0.63 MiB`) slashed Rust tokenizer load time to **`11.0 ms` (`143×` faster)** and enabled stable execution inside a **`64 MB` zero-swap container (`34.7 MiB` peak)**.
2. **External-Data `mmap` & `INT4 b32` Exact Parity:** Splitting protobuf graphs from external weight blobs cut ONNX RSS by `220–280 MiB`. Block-wise `INT4 b32` (`MatMulNBits + GatherBlockQuantized`) achieved **`1.00000000` cosine parity (`0` i8 diff, `0 / 12,800` bit diffs)** between Python ORT and Rust `core-rs` across 100 adversarial probes, outperforming `INT8 Dynamic` in batch consistency, disk size, and RAM.
3. **1M-Pair Distillation + Ridge Procrustes Init:** Preserving all 12 layers of `multilingual-e5-small` (MIT) with closed-form Ridge Procrustes head initialization + `1,000,000` paired PT-BR/EN/CLI/RAG samples pushed `T2-RS-I4-128-V3` (`17.2 MiB`) past **90% retention on all four domains** (`IOT R@5 = 98.0%`, `CLI R@5 = 94.4%`, `RAG NDCG@10 = 94.0%`, `STS = 85.83`).
4. **Bit-Exact Zero-FPU C11 for ESP32:** Dictionary-free `FNV-1a` signed n-gram hashing (`2×` word/bigram polarity boost) + QAT INT8 Residual TinyMLP + integer `isqrt_u64` L2 norm runs in **`1,400 B` static SRAM** with **`Max Abs Diff == 0`** under both GCC 16 and Clang `ASan`/`UBSan` and **zero `malloc`/`free`/`libm` symbols**.

![Tier 2 Distillation Ablation Progression](docs/assets/distillation_ablation.svg)

---

## External Public Benchmark (MTEB v2 / BEIR / MASSIVE vs. 9 Market Baselines)

To validate generalization beyond our curated 720-sample suite, we evaluated our exact production artifacts against **9 real-world market baselines** across **12 official MTEB v2 tasks (14 subsets: Portuguese MTEB(por), Cross-Lingual PT↔EN Belebele, English BEIR, STS, MASSIVE, Banking77)** with strict **zero-contamination hygiene** (`Tatoeba` excluded) and **unified local 1-thread CPU resource profiling** (active runtime weights only, offline cold-start):

![Public MTEB v2 Pareto Frontier](docs/assets/mteb_public_pareto.svg)

| Model | License | Disk | Peak RSS (`1T`) | Cold-Start (`1T`) | Warm `p50` | PT Avg (6) | XL PT↔EN (2) | EN BEIR (3) | Short-7 Avg | **MTEB Avg (14)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` | `Gemma` | `1,210.8 MiB` | `1,226.6 MiB` | `8,095 ms` | `156.0 ms` | `78.65` | `95.58` | `60.67` | `82.72` | `78.86` |
| **`lite-embed-core-v1 (INT4 256d)`** | `Gemma` | **`240.4 MiB`** | **`356.3 MiB`** *(Rust)* | `1,665 ms` | `63.3 ms` | **`77.25`** | **`92.97`** | **`58.29`** | **`82.01`** | **`77.27`** (`98.0%`) |
| `Qwen/Qwen3-Embedding-0.6B` *(Teacher)* | `Apache-2.0` | `~1,200 MiB` | — | — | — | `74.76` | `93.74` | `57.15` | `75.94` | `74.62` |
| `BAAI/bge-m3` *(Teacher)* | `MIT` | `~2,270 MiB` | — | — | — | `76.43` | `92.41` | `49.50` | `77.93` | `73.56` |
| [**`lite-embed-edge-v2 (GGUF Q4_K_M 384d)`**](https://huggingface.co/arthurhdr/lite-embed-edge-v2-GGUF) ⭐ | **`Apache-2.0`** | **`22.2 MiB`** | **`65.2 MiB`** *(llama)* | `403.6 ms` *(srv: 146.5)* | `24.5 ms` | **`71.70`** | **`87.27`** | **`46.09`** | **`72.80`** | **`68.97`** *(F16: 69.04, Q8: 69.01, Q4_0: 68.74)* |
| `intfloat/multilingual-e5-small` | `MIT` | `470.0 MiB` | `981.4 MiB` | `8,260 ms` | `33.7 ms` | `72.06` | `87.17` | `45.96` | `72.31` | `68.78` |
| **`lite-embed-edge-v2 (ONNX INT4 384d)`** ⭐ | **`Apache-2.0`** | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | **`71.54`** | **`86.70`** | **`45.79`** | **`72.41`** | **`68.69`** |
| **`lite-embed-edge-v2 (ONNX INT4 256d MRL)`** | **`Apache-2.0`** | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | `71.55` | `86.55` | `45.79` | `72.39` | **`68.65`** |
| **`lite-embed-edge-v2 (ONNX INT8 384d)`** | **`Apache-2.0`** | `28.6 MiB` | **`49.3 MiB`** *(Rust)* | **`93.6 ms`** | **`8.1 ms`** | `71.44` | `86.53` | `45.42` | `72.62` | **`68.49`** |
| **`lite-embed-edge-v2 (ONNX INT4 128d MRL)`** | **`Apache-2.0`** | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | `71.06` | `84.47` | `44.29` | `72.00` | **`67.67`** |
| `ibm-granite/granite-embedding-107m-multilingual` | `Apache-2.0` | `217.6 MiB` | `946.5 MiB` | `7,685 ms` | `54.4 ms` | `67.96` | `88.68` | `47.01` | `69.02` | `67.26` |
| **`lite-embed-edge-v1 (INT4 128d)`** | `MIT + Gemma` | `17.2 MiB` | `34.7 MiB` *(Rust)* | `83.2 ms` | `15.7 ms` | `69.37` | `80.07` | `36.72` | `72.80` | `64.55` |
| **`lite-embed-edge-v2 (ONNX INT4 64d MRL)`** | **`Apache-2.0`** | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | `69.27` | `77.98` | `37.92` | `70.29` | **`63.91`** |
| `paraphrase-multilingual-MiniLM-L12-v2` | `Apache-2.0` | `476.4 MiB` | `917.4 MiB` | `7,037 ms` | `30.3 ms` | `66.77` | `80.84` | `29.01` | `72.90` | `62.27` |
| `BAAI/bge-small-en-v1.5 (EN)` | `MIT` | `128.2 MiB` | `682.7 MiB` | `5,874 ms` | `35.8 ms` | `54.57` | `51.22` | `54.87` | `65.78` | `59.49` |
| `static-similarity-mrl-multilingual-v1` | `Apache-2.0` | `416.1 MiB` | `952.9 MiB` | `4,911 ms` | `0.3 ms` | `58.52` | `70.83` | `38.82` | `65.57` | `58.71` |
| `all-MiniLM-L6-v2 (EN)` | `Apache-2.0` | `87.4 MiB` | `627.1 MiB` | `6,025 ms` | `16.4 ms` | `50.27` | `43.77` | `48.80` | `64.06` | `54.61` |
| `minishlab/potion-multilingual-128M` | `MIT` | `512.5 MiB` | `2,438.1 MiB` | `6,369 ms` | `0.03 ms` | `53.90` | `64.30` | `34.20` | `60.76` | `53.84` |
| `snowflake-arctic-embed-xs (EN)` | `Apache-2.0` | `87.0 MiB` | `606.1 MiB` | `5,957 ms` | `20.3 ms` | `50.08` | `46.84` | `49.42` | `58.60` | `53.09` |
| **`lite-embed-mcu-v1 (C11 INT8 64d)`** | `Apache-2.0 + Gemma` | **`0.52 MiB`** | **`0.0014 MiB`** *(SRAM)* | **`< 0.01 ms`** | **`0.008 ms`** | — | — | — | **`49.22`** | *(MCU Short-7)* |

- **Highlights (`v0.3.0` Leap — Adaptive Multi-Teacher + WiSE-FT + Block-32 INT4 QAT + Native GGUF):**
  - **All 4 GGUF quantizations measured end-to-end on MTEB-14:** `F16` (`54.1 MiB`) = **`69.04`**, `Q8_0` (`29.5 MiB`) = **`69.01`**, **`Q4_K_M` (`22.2 MiB`) = `68.97`** (`256d: 68.85` still beating `470 MiB` `multilingual-e5-small` `68.78`, **`128d: 68.05`**, `64d: 64.13`), and **`Q4_0` (`19.4 MiB`, pure Block-32 QAT match) = `68.74`** (`NanoMSMARCO_pt = 55.48`, `18.7 ms` `1T` p50, `95.22%` internal retention)!
  - **`lite-embed-edge-v2` ONNX INT4 (`18.6 MiB`, `40.0 MiB` RAM)** scores **`68.69` (`384d`) / `68.65` (`256d`) / `67.67` (`128d`, beating `218 MiB` `granite-107m`!) / `63.91` (`64d`, beating `476 MiB` `paraphrase-mMiniLM`!)**, with **`NanoMSMARCO_pt = 54.88` (`+13.38` vs `edge-v1`)**, **`SciFact = 61.33`**, and **`ArguAna = 50.01`**. See [BENCHMARK.md §6](BENCHMARK.md#6-benchmarks-públicos-externos-mteb-v2--beir--massive--mtebpor-vs-9-baselines-de-mercado).

---

## Quickstart (4 Ways to Run Offline)

### 0. Ollama & `llama.cpp` (Native GGUF — `22.2 MiB` `Q4_K_M`, Apache-2.0)
```bash
# One-command Ollama pull from the dedicated GGUF repo
ollama pull hf.co/arthurhdr/lite-embed-edge-v2-GGUF:Q4_K_M

# Or run directly with llama.cpp OpenAI-compatible /v1/embeddings server
llama-server -hf arthurhdr/lite-embed-edge-v2-GGUF:Q4_K_M --embedding --pooling mean --embd-normalize 2 --port 8080
```

### 1. Zero-Python Rust CLI (`lite-embed`) — Linux, macOS, Windows, Raspberry Pi
Download the precompiled binary from [GitHub Releases](https://github.com/arthurhdr/lite-embedding-agent/releases) (or build with `cd runtime/core-rs && cargo build --release`):

```bash
# 1. Pull Tier 2 Edge v2 INT4 (18.6 MiB, Apache-2.0) + official ONNX Runtime with SHA-256 verification
lite-embed pull edge-int4 --with-ort

# Inspect locally cached models & auto-detected ONNX Runtime library
lite-embed models

# 2. Encode text -> strict JSON on stdout (supports MRL dim=384/256/128/64, Unix-pipe safe)
lite-embed encode --model edge-int4 --dim 384 --format i8 "apagar as luzes do escritório agora"

# Offline cross-lingual semantic intent routing (PT-BR query -> EN canonical intents)
lite-embed route \
  --model edge-int4 \
  --dim 384 --top-k 3 \
  --intents data/benchmarks/iot_intents_corpus.jsonl \
  "apagar as luzes do escritório agora"

# Semantic Unix pipe filter (keep log lines semantically matching a query)
cat /var/log/app.log | lite-embed route \
  --model edge-int4 \
  --match "disk permission denied error" --min-score 0.55

# 3. Drop-in OpenAI-compatible /v1/embeddings server (< 45 MiB RAM in 64 MB container!)
lite-embed serve --model edge-int4 --port 8080 --dim 384 --threads 2
```

Use directly with the standard `openai` SDK, LangChain, LlamaIndex, or OpenWebUI (zero code changes):
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.embeddings.create(model="edge-int4", input=["apagar as luzes do escritório"], dimensions=256)
print(len(resp.data[0].embedding), resp.usage.prompt_tokens)
```

### 2. Native Python SDK (`lite-embed` via Rust PyO3 — Zero PyTorch, Zero Python Deps!)
Install the prebuilt ABI3 wheel (`Python 3.9–3.14`) from [GitHub Releases](https://github.com/arthurhdr/lite-embedding-agent/releases) or build locally with `maturin develop --release -m runtime/py-lite-embed/Cargo.toml`:

```python
from lite_embed import LiteEmbedder

# Auto-pulls 18.6 MiB Apache-2.0 edge-v2 + official ONNX Runtime with SHA-256 verification
# Runs in < 80 MiB RSS, ~110 ms cold-start, ~13 ms warm p50 (zero PyTorch / zero NumPy!)
emb = LiteEmbedder.from_pretrained("edge-int4", threads=1)

vecs = emb.encode(["apagar as luzes do escritório", "Turn off the lights"], dim=384)
print("Cosine:", emb.similarity("apagar as luzes do escritório", "Turn off the office lights"))
print("Route:", emb.route("apagar as luzes", {"off": "Turn off office lights", "on": "Turn on lights"}))
```

### 3. Static C11 / ESP32 (`lite-mcu`) — Zero `malloc`, Zero FPU, `1.4 KB` SRAM
```c
#include "lite_mcu.h"
#include "lite_mcu_weights.h" // 537 KB const uint8_t[] in Flash (.rodata)

static uint8_t s_arena[LITE_MCU_DEFAULT_ARENA_BYTES]; // 2 KB static SRAM (1,400 B required)
static int8_t  s_vec[64];

lite_mcu_ctx_t ctx = { lite_mcu_weights_blob, s_arena, sizeof(s_arena), 0 };
lite_mcu_init(&ctx);
lite_mcu_encode_i8(&ctx, "apagar as luzes do escritorio agora", s_vec);
```
See the complete ESP-IDF smart-home router project in [`runtime/mcu-esp32/examples/esp32_iot_router/`](runtime/mcu-esp32/examples/esp32_iot_router/).

---

## Repository Structure

```text
lite-embedding-agent/
├── lab/                     # Python compression, distillation & evaluation lab (uv + mypy --strict)
│   ├── src/lite_lab/        # baseline/, compression/, tokenizer/, distillation/, exporters/, mcu/, eval/
│   └── tests/               # 24 unit & SHA256 integrity tests
├── runtime/
│   ├── core-rs/             # Universal zero-Python Rust engine, CLI (`pull`/`serve`/`route`) & HTTP server
│   ├── py-lite-embed/       # Native Rust PyO3 (`abi3-py39`) Python SDK (zero PyTorch, zero Python deps)
│   └── mcu-esp32/           # Pure static C11 ESP32 component + host sanitizer tests + ESP-IDF example
├── configs/                 # Reproducible YAML experiment configs (zero hardcoded magic numbers)
├── data/benchmarks/         # 720-sample bilingual PT-BR/EN benchmark suite + SHA256 manifest.json
├── docs/
│   ├── assets/              # Deterministic SVG Pareto, latency & ablation charts
│   └── paper/               # Research Technical Report (Markdown + arXiv-style LaTeX)
├── scripts/                 # Parity auditor, Docker cgroups harnesses, cross-build, HF publisher, charts
├── ARCHITECTURE.md          # 3-Tier system contracts (Manifest, Rust core, C11 MCU ABI)
├── BENCHMARK.md             # Single source of truth: all measured metrics, parity & negative results
└── ROADMAP.md               # Phase 0–6 execution record & v0.2 -> v1.0 roadmap
```

---

## Pretrained Models & Benchmark Suite on Hugging Face Hub

| Repository | Description | Size | License |
| :--- | :--- | :---: | :--- |
| **[`arthurhdr/lite-embed-edge-v2`](https://huggingface.co/arthurhdr/lite-embed-edge-v2)** ⭐ | **Recommended Tier 2 v2 (`edge-int4`)**: `int4/`, `int8/`, `fp32/` ONNX + root `SentenceTransformers` Safetensors + `16.4k` dual tokenizer + `384d/256d/128d/64d` MRL (`68.69` MTEB v2) | `18.6 MiB` (INT4) | **Apache-2.0 (100% permissive)** |
| **[`arthurhdr/lite-embed-edge-v2-GGUF`](https://huggingface.co/arthurhdr/lite-embed-edge-v2-GGUF)** ⭐ | **Dedicated Ollama / `llama.cpp` GGUF Suite**: `Q4_K_M` (**`68.97` MTEB v2** — beats `470 MiB` `e5-small`!), `Q4_0`, `Q8_0`, `F16` + `gguf_manifest.json` | `22.2 MiB` (`Q4_K_M`) | **Apache-2.0 (100% permissive)** |
| **[`arthurhdr/lite-embed-edge-v1`](https://huggingface.co/arthurhdr/lite-embed-edge-v1)** | Legacy Tier 2 v1 (`edge-v1-int4`): `int4/`, `int8/`, `fp32/` ONNX + `10.2k` Unigram (`128d/64d`) | `17.2 MiB` (INT4) | MIT backbone + Gemma Terms |
| **[`arthurhdr/lite-embed-mcu-v1`](https://huggingface.co/arthurhdr/lite-embed-mcu-v1)** | **Tier 3 ESP32 (`T3-MCU-64`)**: `.bin`, `.h`, 100-probe golden parity file | `537 KB` | Apache-2.0 + Gemma Terms |
| **[`arthurhdr/lite-embed-core-v1`](https://huggingface.co/arthurhdr/lite-embed-core-v1)** | **Tier 1 (`T1`)**: Quantized `embeddinggemma-300m` ONNX `int4/` & `int8/` | `240.4 MiB` (INT4) | Gemma Terms of Use |
| **[`arthurhdr/lite-embed-bench-pt-en`](https://huggingface.co/arthurhdr/lite-embed-bench-pt-en)** | **Benchmark Dataset**: 720 bilingual PT-BR/EN queries & corpora (`manifest.json`) | `~180 KB` | CC-BY-4.0 |

---

## Roadmap (`v0.1.0` → `v1.0.0`)

- **`v0.1.0` (Released):** Complete 3-tier system (`core-rs`, `lite-edge` 1M-pair distillation, `mcu-esp32` C11), 5-target release binaries, Hugging Face Collection, CI/CD, and Technical Report.
- **`v0.2.0` (Released):** Official zero-contamination **MTEB v2 / BEIR / MASSIVE / MTEB(por)** public benchmark against 9 market baselines, zero-friction `lite-embed pull --with-ort` + cache/aliases, OpenAI-compatible `lite-embed serve` (`41.7 MiB` RAM in `64 MB` Docker), and native zero-PyTorch Python SDK (`runtime/py-lite-embed/` PyO3 `abi3-py39`).
- **`v0.3.0` (Ready for Release):** **100% Apache-2.0 `lite-embed-edge-v2` (ONNX + SentenceTransformers) & Dedicated `lite-embed-edge-v2-GGUF` (Ollama / `llama.cpp`)** — Adaptive Multi-Teacher (`BAAI/bge-m3` + `Qwen3-Embedding-0.6B`), Cross-Encoder Hard-Negative `WiSE-FT (0.80A+0.20B)`, Pure Multi-Scale Block-32 INT4 QAT, dual-synced `16.4k` Unigram (`tokenizer.json` + `sentencepiece.bpe.model`), native `384d` MRL (`[64, 128, 256, 384]`) -> **`22.2 MiB` GGUF `Q4_K_M` `68.97` MTEB v2 (beats `470 MiB` `multilingual-e5-small`!)**, **`18.6 MiB` ONNX INT4 `68.69` (`40.0 MiB` RAM)**, **`28.6 MiB` ONNX INT8 `8.1 ms` p50**, default `edge-int4` alias + Linux `manylinux_2_28` wheel fix.
- **`v0.4.0` → `v1.0.0`:** Physical RPi / ESP32-S3 mW power telemetry, persistent `sqlite-vec` + FTS5 hybrid index, and 1D-CNN INT8 Tier 3.

---

## Licensing & Citation

* **Source code:** [Apache License 2.0](LICENSE) — see [NOTICE](NOTICE).
* **Model weights:** See [MODEL_LICENSE_NOTICE.md](MODEL_LICENSE_NOTICE.md) (Gemma Terms of Use attribution & Prohibited Use Policy compliance).
* **Citation:** Use GitHub's *"Cite this repository"* button or [`CITATION.cff`](CITATION.cff):

```bibtex
@software{darosa2026liteembeddingagent,
  author  = {da Rosa, Arthur Hugo},
  title   = {lite-embedding-agent: Three-Tier Offline Semantic Embeddings from 1.6 GB to 1.4 KB SRAM},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/arthurhdr/lite-embedding-agent}
}
```
