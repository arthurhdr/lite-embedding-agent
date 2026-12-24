# lite-embedding-agent

[![CI](https://github.com/arthurhdr/lite-embedding-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/arthurhdr/lite-embedding-agent/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/arthurhdr/lite-embedding-agent?include_prereleases&color=3fb950)](https://github.com/arthurhdr/lite-embedding-agent/releases)
[![Hugging Face Collection](https://img.shields.io/badge/HuggingFace-Collection%20v0.1-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/collections/arthurhdr/lite-embedding-agent-v01-6b2d5e4fd79da335e904b5d4)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Model Weights: Gemma Terms](https://img.shields.io/badge/Model%20Weights-Gemma%20Terms-orange.svg)](MODEL_LICENSE_NOTICE.md)

**Offline bilingual (PT-BR & EN) semantic embeddings engineered from `1.6 GB` down to `1.4 KB` SRAM — with zero Python at runtime.**

`lite-embedding-agent` is an end-to-end **ML compression laboratory + production systems runtime** derived from [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m). Rather than stopping at GPU accuracy metrics, every artifact is validated under **hard-capped zero-swap Docker `cgroups`**, **100-probe numerical parity**, and **compiler sanitizers (`ASan`/`UBSan`)** across three hardware tiers:

| Tier | Artifact | Runtime | Disk / Flash | Peak RAM / SRAM | Cold-Start (`1T`) | Warm `p50` (`1T`) | Bytes / Vec | Composite Retention | Mean `R@5` Retention |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base** | `google/embeddinggemma-300m` | Python PyTorch FP32 | `1,210.8 MiB` | `1,639.5 MiB` | `7,911.4 ms` | `128.3 ms` | `3,072 B` | `100.0%` | `100.0%` |
| **Tier 1** | **[`lite-embed-core-v1`](https://huggingface.co/arthurhdr/lite-embed-core-v1)** (`T1-RS-I4-256`) | Rust `core-rs` (`0` Python) | `240.4 MiB` (`5.0×`) | `356.3 MiB` (`512M` cap) | `1,496.6 ms` | `90.9 ms` | `256 B` (`12×`) | **`98.59%`** | **`99.62%`** |
| **Tier 2** ⭐ | **[`lite-embed-edge-v1`](https://huggingface.co/arthurhdr/lite-embed-edge-v1)** (`T2-RS-I4-128-V3`) | Rust `core-rs` (`0` Python) | **`17.2 MiB`** (`70.4×`) | **`34.7 MiB`** (`64M` cap!) | **`83.2 ms`** | **`15.7 ms`** | **`128 B`** (`24×`) | **`93.82%`** | **`98.07%`** |
| **Tier 2 Speed** | **[`lite-embed-edge-v1`](https://huggingface.co/arthurhdr/lite-embed-edge-v1)** (`T2-RS-I8-128-V3`) | Rust `core-rs` (`0` Python) | `26.2 MiB` (`46.3×`) | `45.6 MiB` (`64M` cap!) | **`84.6 ms`** | **`8.1 ms`** | `128 B` (`24×`) | `92.99%` | `97.71%` |
| **Tier 3** | **[`lite-embed-mcu-v1`](https://huggingface.co/arthurhdr/lite-embed-mcu-v1)** (`T3-MCU-64`) | **Static C11 (`0` malloc/FPU)** | **`537 KB`** (`2,308×`) | **`1.4 KB` SRAM!** | `< 0.01 ms` | **`8.2 µs`** *(host)* | **`64 B / 8 B`** | `80.9%` *(`IOT R@5`)* | `Max Abs Diff = 0` |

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

## Quickstart (3 Ways to Run Offline)

### 1. Zero-Python Rust CLI (`lite-embed`) — Linux, macOS, Windows, Raspberry Pi
Download the precompiled binary from [GitHub Releases](https://github.com/arthurhdr/lite-embedding-agent/releases) (or build with `cd runtime/core-rs && cargo build --release`) and pull the `17.2 MiB` Tier 2 bundle from Hugging Face:

```bash
# Download Tier 2 Edge INT4 model (17.2 MiB total)
hf download arthurhdr/lite-embed-edge-v1 --include "int4/*" --local-dir ./models/edge

# Encode text -> strict JSON on stdout (diagnostics on stderr, Unix-pipe safe)
lite-embed encode \
  --model-dir ./models/edge/int4 \
  --dim 128 --format i8 \
  "apagar as luzes do escritório agora"

# Offline cross-lingual semantic intent routing (PT-BR query -> EN canonical intents)
lite-embed route \
  --model-dir ./models/edge/int4 \
  --dim 128 --top-k 3 \
  --intents data/benchmarks/iot_intents_corpus.jsonl \
  "apagar as luzes do escritório agora"

# Semantic Unix pipe filter (keep log lines semantically matching a query)
cat /var/log/app.log | lite-embed route \
  --model-dir ./models/edge/int4 \
  --match "disk permission denied error" --threshold 0.55
```

### 2. Python Pure ONNX Runtime (Zero PyTorch Dependency)
```python
from pathlib import Path
from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend

engine = OnnxEmbeddingBackend(Path("./models/edge/int4"), num_threads=2)
q = engine.encode(["apagar as luzes do escritório"], prompt_name="query", target_dim=128)
d = engine.encode(["Turn off the office lights completely"], prompt_name="document", target_dim=128)
print(f"Cosine similarity: {float((q @ d.T)[0, 0]):.4f}")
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
│   ├── core-rs/             # Universal zero-Python Rust engine & `lite-embed` CLI (forbid unsafe)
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
| **[`arthurhdr/lite-embed-edge-v1`](https://huggingface.co/arthurhdr/lite-embed-edge-v1)** | **Recommended Tier 2 (`T2-B v3`)**: `int4/`, `int8/`, `fp32/` ONNX + `10.2k` Unigram tokenizer | `17.2 MiB` (INT4) | MIT backbone + Gemma Terms |
| **[`arthurhdr/lite-embed-mcu-v1`](https://huggingface.co/arthurhdr/lite-embed-mcu-v1)** | **Tier 3 ESP32 (`T3-MCU-64`)**: `.bin`, `.h`, 100-probe golden parity file | `537 KB` | Apache-2.0 + Gemma Terms |
| **[`arthurhdr/lite-embed-core-v1`](https://huggingface.co/arthurhdr/lite-embed-core-v1)** | **Tier 1 (`T1`)**: Quantized `embeddinggemma-300m` ONNX `int4/` & `int8/` | `240.4 MiB` (INT4) | Gemma Terms of Use |
| **[`arthurhdr/lite-embed-bench-pt-en`](https://huggingface.co/arthurhdr/lite-embed-bench-pt-en)** | **Benchmark Dataset**: 720 bilingual PT-BR/EN queries & corpora (`manifest.json`) | `~180 KB` | CC-BY-4.0 |

---

## Roadmap (`v0.1.0` → `v1.0.0`)

- **`v0.1.0` (Current):** Complete 3-tier system (`core-rs`, `lite-edge` 1M-pair distillation, `mcu-esp32` C11), 5-target release binaries, Hugging Face Collection, CI/CD, and Technical Report.
- **`v0.2.0`:** Physical edge hardware telemetry (Raspberry Pi Zero 2 W / RPi 5 / ESP32-S3 with power measurements in mW), `lite-embed pull` HF downloader, and PyO3 / C-FFI bindings.
- **`v0.3.0`:** Expanded 3,000+ sample benchmark + MTEB-PT evaluation, native QAT INT4, and persistent hybrid `sqlite-vec` / FTS5 indexing.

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
  version = {0.1.0},
  url     = {https://github.com/arthurhdr/lite-embedding-agent}
}
```
