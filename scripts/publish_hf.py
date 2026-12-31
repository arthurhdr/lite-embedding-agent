#!/usr/bin/env python3
# ruff: noqa: E501
"""Reproducible Hugging Face Hub publisher for `lite-embedding-agent`.

Creates/updates structured repositories under the authenticated HF namespace (`arthurhdr`):
  1. `lite-embed-edge-v2`   (Tier 2 v2 — 100% MIT: 19.0 MiB INT4, 28.7 MiB INT8, 108.4 MiB FP32 + 16.4k tok)
  2. `lite-embed-edge-v1`   (Tier 2 v1: 17.2 MiB INT4, 26.2 MiB INT8, 99 MiB FP32 + 10.2k tok)
  3. `lite-embed-mcu-v1`    (Tier 3: 537 KB ESP32 C11 static weights, header, 100-probe golden)
  4. `lite-embed-core-v1`   (Tier 1: 240.4 MiB INT4 + 335.2 MiB INT8 ONNX EmbeddingGemma)
  5. `lite-embed-bench-pt-en` (Dataset: 720 bilingual PT-BR/EN samples + SHA256 manifest.json)
And links them into a unified Hugging Face Collection.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("HF_TOKEN not found in environment or .env")


def _edge_v2_model_card(ns: str) -> str:
    return f"""---
license: apache-2.0
language:
  - pt
  - en
pipeline_tag: sentence-similarity
library_name: sentence-transformers
base_model:
  - BAAI/bge-m3
  - Qwen/Qwen3-Embedding-0.6B
  - intfloat/multilingual-e5-small
tags:
  - embeddings
  - edge-ai
  - onnx
  - gguf
  - int4
  - int8
  - qat
  - matryoshka
  - knowledge-distillation
  - multi-teacher
  - rust
  - offline
  - apache-2.0
  - portuguese
  - english
---

# lite-embed-edge-v2 (Tier 2 v2 — Apache-2.0, `18.6 MiB` ONNX / `22.2 MiB` GGUF, `384d` MRL)

**`18.6 MiB` ONNX INT4 / `22.2 MiB` GGUF Q4_K_M, 100% Apache-2.0 offline bilingual (PT-BR & EN) semantic embedding model running in `40.0 MiB` RAM (`64 MB` hard-cap zero-swap container) — scoring `68.97` (`GGUF Q4_K_M`) and `68.69` (`ONNX INT4`) on external public MTEB v2, outperforming `intfloat/multilingual-e5-small` (`470 MiB`, `68.78`) at `21×–25×` smaller disk size.**

> **Looking for Ollama / `llama.cpp` / LM Studio GGUF weights?** See the dedicated GGUF repository: [**`{ns}/lite-embed-edge-v2-GGUF`**](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF) (`F16`, `Q8_0`, `Q4_K_M`, `Q4_0` — ready for `ollama run hf.co/{ns}/lite-embed-edge-v2-GGUF:Q4_K_M`).

Part of the [**lite-embedding-agent**](https://github.com/arthurhdr/lite-embedding-agent) three-tier edge embedding ecosystem (`lite-embed` Rust CLI, OpenAI-compatible HTTP server, zero-PyTorch Python SDK, and native `llama.cpp` GGUF).

![Public MTEB v2 Pareto Frontier](assets/mteb_public_pareto.svg)

## Highlights

- **100% Permissive Apache-2.0 License:** Zero Gemma Terms. Pure 12-layer `XLMRobertaModel` initialized from `intfloat/multilingual-e5-small` (MIT), distilled via adaptive **Multi-Teacher Ensemble (`BAAI/bge-m3` MIT + `Qwen/Qwen3-Embedding-0.6B` Apache-2.0)** + Cross-Encoder hard-negative mining (`BAAI/bge-reranker-v2-m3` Apache-2.0) merged via **WiSE-FT (`0.80·Stage1 + 0.20·Stage2`)** + **Multi-Scale Block-32 INT4 QAT**.
- **Beats 470 MiB `multilingual-e5-small` at `21×–25×` Smaller Disk Size:**
  - **`GGUF Q4_K_M (22.2 MiB)`:** **`68.97`** MTEB v2 Overall (`+0.19` above `470 MiB` `multilingual-e5-small` `68.78`; `+1.71` above `granite-107m` `67.26`; `+6.70` above `paraphrase-multilingual-MiniLM-L12` `62.27`).
  - **`ONNX INT4 (18.6 MiB)`:** **`68.69`** MTEB v2 Overall (`99.87%` of `470 MiB` `multilingual-e5-small`, **`NanoMSMARCO_pt = 54.88`** [`+13.38` vs `edge-v1`!], **`SciFact = 61.33`**, **`ArguAna = 50.01`**, **`XL Belebele PT↔EN = 86.70`**).
  - **Even at `128d` MRL (`67.67`):** beats `217.6 MiB` `ibm-granite/granite-embedding-107m-multilingual` (`67.26`)!
  - **Even at `64d` MRL (`63.91`):** beats `476.4 MiB` `paraphrase-multilingual-MiniLM-L12-v2` (`62.27`)!
- **Runs Inside a `64 MB` Zero-Swap Container:** Measured **`40.02 MiB` `cgroup memory.peak`**, **`94.1 ms` cold-start**, and **`15.5 ms` warm `p50`** (`INT4`) or **`49.33 MiB` RAM / `8.1 ms` warm `p50`** (`INT8`, `123 qps` on 1 CPU core).
- **Native 4-Level Matryoshka (`384d` / `256d` / `128d` / `64d`):** Zero custom `2_Dense` projection layer — pure `XLMRobertaModel` works natively in `SentenceTransformers`, `ONNX Runtime`, Rust `core-rs`, `llama.cpp`, and `Ollama`.
- **Dual-Synced Pruned Tokenizer (`16,384` Unigram):** Both `tokenizer.json` and `sentencepiece.bpe.model` (Fairseq offset synced) verified at **100% bit-exact token-ID parity** across Python `tokenizers`, Rust `core-rs`, and C++ `llama.cpp`.
- **Bit-Exact 4-Way Numerical Parity:** Python ORT ↔ Rust `core-rs` `mean_cos = 1.00000000`, `min_cos = 0.99999995`, `i8_max_abs_diff = 0`, **`0 / 38,400` bit diffs** across 100 adversarial probes.

## External Public Benchmark (MTEB v2 / BEIR / MASSIVE — Zero Contamination)

Evaluated on **12 official MTEB v2 tasks (`14` subsets; `Tatoeba` excluded for strict zero contamination)** with official per-model prompts and unified local 1-thread CPU resource profiling (`mteb==2.28.16`):

| Model | License | Dim | Disk | Peak RAM (`1T`) | Cold-Start (`1T`) | Warm `p50` | PT Avg (6) | XL PT↔EN (2) | EN BEIR (3) | Short-7 Avg | **Overall (14)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` | `Gemma` | `768` | `1,210.8 MiB` | `1,226.6 MiB` | `8,095 ms` | `156.0 ms` | `78.65` | `95.58` | `60.67` | `82.72` | `78.86` |
| [`{ns}/lite-embed-core-v1`](https://huggingface.co/{ns}/lite-embed-core-v1) (`INT4`) | `Gemma` | `256` | `240.4 MiB` | `356.3 MiB` *(Rust)* | `1,665 ms` | `63.3 ms` | `77.25` | `92.97` | `58.29` | `82.01` | `77.27` |
| `Qwen/Qwen3-Embedding-0.6B` *(Teacher)* | `Apache-2.0` | `1024` | `~1,200 MiB` | — | — | — | `74.76` | `93.74` | `57.15` | `75.94` | `74.62` |
| `BAAI/bge-m3` *(Teacher)* | `MIT` | `1024` | `~2,270 MiB` | — | — | — | `76.43` | `92.41` | `49.50` | `77.93` | `73.56` |
| [**`lite-embed-edge-v2 (GGUF Q4_K_M 384d)`**](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF) ⭐ | **`Apache-2.0`** | **`384`** | **`22.2 MiB`** | **`64.9 MiB`** *(llama)* | **`146.5 ms`** | **`16.7 ms`** | **`71.70`** | **`87.27`** | **`46.09`** | **`72.80`** | **`68.97`** |
| `intfloat/multilingual-e5-small` | `MIT` | `384` | `470.0 MiB` | `981.4 MiB` | `8,260 ms` | `33.7 ms` | `72.06` | `87.17` | `45.96` | `72.31` | `68.78` |
| **`lite-embed-edge-v2 (ONNX INT4 384d)`** ⭐ | **`Apache-2.0`** | **`384`** | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | **`71.54`** | **`86.70`** | **`45.79`** | **`72.41`** | **`68.69`** |
| **`lite-embed-edge-v2 (ONNX INT4 256d MRL)`** | **`Apache-2.0`** | `256` | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | `71.55` | `86.55` | `45.79` | `72.39` | **`68.65`** |
| **`lite-embed-edge-v2 (ONNX INT8 384d)`** | **`Apache-2.0`** | `384` | `28.6 MiB` | **`49.3 MiB`** *(Rust)* | **`93.6 ms`** | **`8.1 ms`** | `71.44` | `86.53` | `45.42` | `72.62` | **`68.49`** |
| **`lite-embed-edge-v2 (ONNX INT4 128d MRL)`** | **`Apache-2.0`** | `128` | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | `71.06` | `84.47` | `44.29` | `72.00` | **`67.67`** |
| `ibm-granite/granite-embedding-107m` | `Apache-2.0` | `384` | `217.6 MiB` | `946.5 MiB` | `7,685 ms` | `54.4 ms` | `67.96` | `88.68` | `47.01` | `69.02` | `67.26` |
| [`{ns}/lite-embed-edge-v1`](https://huggingface.co/{ns}/lite-embed-edge-v1) (`INT4 128d`) | `MIT + Gemma` | `128` | `17.2 MiB` | `34.7 MiB` *(Rust)* | `83.2 ms` | `15.7 ms` | `69.37` | `80.07` | `36.72` | `72.80` | `64.55` |
| **`lite-embed-edge-v2 (ONNX INT4 64d MRL)`** | **`Apache-2.0`** | `64` | **`18.6 MiB`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`15.5 ms`** | `69.27` | `77.98` | `37.92` | `70.29` | **`63.91`** |
| `paraphrase-multilingual-MiniLM-L12` | `Apache-2.0` | `384` | `476.4 MiB` | `917.4 MiB` | `7,037 ms` | `30.3 ms` | `66.77` | `80.84` | `29.01` | `72.90` | `62.27` |
| `static-similarity-mrl-multilingual` | `Apache-2.0` | `1024` | `416.1 MiB` | `952.9 MiB` | `4,911 ms` | `0.3 ms` | `58.52` | `70.83` | `38.82` | `65.57` | `58.71` |
| `minishlab/potion-multilingual-128M` | `MIT` | `256` | `512.5 MiB` | `2,438.1 MiB` | `6,369 ms` | `0.03 ms` | `53.90` | `64.30` | `34.20` | `60.76` | `53.84` |

## Runtime Variants (`64 MB` Zero-Swap Docker `cgroups`, `1 vCPU`, `BS=1`)

| Variant | Location | Disk | `cgroup memory.peak` | Cold-Start (`1T`) | Warm `p50` (`1T`) | Internal 720-Sample Ret. *(vs. Gemma-300M)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`edge-v2-int4` (Recommended ONNX)** | `int4/` | **`18.62 MiB`** | **`40.02 MiB`** | `94.1 ms` | `15.5 ms` | **`94.30%`** (`256d: 94.46%`, `128d: 94.09%`, `STS 98.69%`) |
| **`edge-v2-int8` (Sub-9ms Speed)** | `int8/` | `28.57 MiB` | `49.33 MiB` | **`93.6 ms`** | **`8.1 ms`** | **`94.70%`** (`IOT R@1 85.0%`, `RAG R@5 98.89%`) |
| `edge-v2-fp32` (ONNX Reference) | `fp32/` | `108.04 MiB` | — | — | — | **`95.48%`** (`CLI 95.13%`, `RAG 95.89%`, `STS 98.08%`) |
| `SentenceTransformers` (HF Root) | `/` | `106.57 MiB` | — | — | — | `95.48%` |
| [**`GGUF Q4_K_M`**](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF) | `-GGUF` repo | **`22.22 MiB`** | `65.2 MiB` *(HTTP)* | `146.5 ms` | `24.5 ms` | **`95.08%`** (`128d: 94.69%`), **MTEB-14 = `68.97`** (`128d: 68.05`) |
| [**`GGUF Q4_0`**](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF) | `-GGUF` repo | **`19.35 MiB`** | `70.7 MiB` *(HTTP)* | `387.8 ms` | **`18.7 ms`** | **`95.22%`** (`128d: 94.17%`), **MTEB-14 = `68.74`** (`128d: 67.64`) |
| [**`GGUF Q8_0`**](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF) | `-GGUF` repo | `29.47 MiB` | `71.2 MiB` *(HTTP)* | `388.6 ms` | `22.0 ms` | **`95.04%`** (`128d: 94.65%`), **MTEB-14 = `69.01`** (`128d: 67.90`) |
| [**`GGUF F16`**](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF) | `-GGUF` repo | `54.08 MiB` | `93.7 MiB` *(HTTP)* | `352.7 ms` | `27.4 ms` | **`95.02%`** (`128d: 94.59%`), **MTEB-14 = `69.04`** (`128d: 67.91`) |

## Quickstart

### 1. Rust Zero-Python CLI & OpenAI HTTP Server (`lite-embed`)
```bash
# One-command pull with automatic SHA-256 verification + ORT runtime bootstrap
lite-embed pull edge-int4 --with-ort

# Encode directly from CLI (stdout is pure JSON; logs go to stderr)
lite-embed encode --model edge-int4 --dim 384 --format i8 "apagar as luzes do escritório"

# Start an OpenAI-compatible local embeddings server (< 42 MiB RAM!)
lite-embed serve --model edge-int4 --port 8080
```

### 2. Zero-PyTorch Native Python SDK (`lite-embed`, PyO3)
```python
from lite_embed import LiteEmbedder

emb = LiteEmbedder.from_pretrained("edge-int4", threads=1)
print("Cosine:", emb.similarity("apagar as luzes do escritório", "Turn off the office lights", dim=384))
vecs = emb.encode(["apagar as luzes do escritório", "Turn off the lights"], dim=256)
```

### 3. Standard `sentence-transformers` (PyTorch / HF Hub)
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{ns}/lite-embed-edge-v2")
q = model.encode("query: apagar as luzes do escritório", normalize_embeddings=True)
d = model.encode("passage: Turn off the office lights", normalize_embeddings=True)
print("Cosine:", float(q @ d))
```

### 4. Ollama / `llama.cpp` (via [`{ns}/lite-embed-edge-v2-GGUF`](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF))
```bash
ollama run hf.co/{ns}/lite-embed-edge-v2-GGUF:Q4_K_M
# or directly with llama-server:
llama-server -hf {ns}/lite-embed-edge-v2-GGUF:Q4_K_M --embedding --pooling mean --port 8080
```

## Architecture & Training Recipe
- **Student Backbone:** 12 intact Transformer layers (`intfloat/multilingual-e5-small`, MIT), pure `XLMRobertaModel` (`384d` native, zero `2_Dense` layer), dual-synced Unigram vocabulary pruned `250k -> 16,384` (`848 KB` `tokenizer.json` + `486 KB` `sentencepiece.bpe.model`).
- **Stage 1 — Adaptive Multi-Teacher Ensemble Distillation (`Checkpoint A`):** Frozen `BAAI/bge-m3` (`1024d`, MIT) + `Qwen/Qwen3-Embedding-0.6B` (`1024d`, Apache-2.0) with empirically calibrated adaptive domain weights (`0.35/0.65` on Retrieval/BEIR/Sci/Code, `0.60/0.40` on STS/NLI/Intent, `0.45/0.55` global `PCA-384` basis) over `1.0M` zero-contamination PT-BR/EN pairs (`KL-Ranking + RelMSE + Cosine + Masked InfoNCE` across MRL `[64, 128, 256, 384]`).
- **Stage 2 — Cross-Encoder Hard-Negative Refinement + WiSE-FT (`0.80·A + 0.20·B`):** `165,858` `1+7` hard-negative groups scored by `BAAI/bge-reranker-v2-m3` (Apache-2.0), linearly merged with Stage 1 via **WiSE-FT (`alpha = 0.80`)** — preserving isotropic global BEIR geometry while boosting `NanoMSMARCO_pt`, `SciFact`, and `Banking77` (`FP32 MTEB-14 = 69.38`).
- **Stage 3 — Pure Multi-Scale Block-32 INT4 QAT:** Zero-drift self-distillation (`FakeQuantBlock4BitSTE`, `block_size=32`, symmetric) over `180k` balanced texts across all 4 MRL scales (`[384, 256, 128, 64]`).

## License
Released under the **Apache-2.0 License**. All initialization weights (`intfloat/multilingual-e5-small`, MIT) and distillation teachers (`BAAI/bge-m3`, MIT; `Qwen/Qwen3-Embedding-0.6B`, Apache-2.0; `BAAI/bge-reranker-v2-m3`, Apache-2.0) are 100% commercially permissive.
"""


def _edge_v2_gguf_model_card(ns: str) -> str:
    return f"""---
license: apache-2.0
language:
  - pt
  - en
pipeline_tag: sentence-similarity
library_name: gguf
base_model:
  - {ns}/lite-embed-edge-v2
  - BAAI/bge-m3
  - Qwen/Qwen3-Embedding-0.6B
  - intfloat/multilingual-e5-small
tags:
  - gguf
  - llama-cpp
  - ollama
  - lm-studio
  - embeddings
  - edge-ai
  - qat
  - matryoshka
  - apache-2.0
  - portuguese
  - english
---

# lite-embed-edge-v2-GGUF (`22.2 MiB` Q4_K_M — Native Ollama & `llama.cpp`, Apache-2.0)

**Official GGUF quantization suite for [`{ns}/lite-embed-edge-v2`](https://huggingface.co/{ns}/lite-embed-edge-v2) (`XLMRobertaModel`, native `384d` MRL `[64, 128, 256, 384]`, mean pooling, L2 normalized, 100% Apache-2.0).**

- **`lite-embed-edge-v2-q4_k_m.gguf` (`22.22 MiB`) scores `68.97` on official external MTEB v2 (14 PT/EN/XL/BEIR subsets)** — **outperforming `intfloat/multilingual-e5-small` (`470.0 MiB`, `68.78`) by `+0.19` at `21.2×` smaller disk size!**
- Verified at **100% bit-exact token-ID parity** between `llama.cpp` Unigram (`sentencepiece.bpe.model`) and Hugging Face `tokenizer.json` (including Portuguese diacritics) and **`mean_cosine = 0.9945`** (`Q4_K_M`) / **`0.9982`** (`F16`) against ONNX FP32 via live `llama-server --embedding`.

![Public MTEB v2 Pareto Frontier](assets/mteb_public_pareto.svg)

## Available GGUF Quantizations (All 4 Measured End-to-End on MTEB v2)

| File | Quant | Disk | Mean Cos *(vs ONNX FP32)* | Peak RSS (`1T`) | Warm `p50` (`1T`) | **MTEB-14 (`384d`)** | **MTEB-14 (`128d` MRL)** | Internal 720 (`384d`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lite-embed-edge-v2-f16.gguf` | `F16` | `54.08 MiB` | `0.998161` | `93.7 MiB` | `27.4 ms` | **`69.04`** | `67.91` | `95.02%` |
| `lite-embed-edge-v2-q8_0.gguf` | `Q8_0` | `29.47 MiB` | `0.997853` | `71.2 MiB` | `22.0 ms` | **`69.01`** | `67.90` | `95.04%` |
| `lite-embed-edge-v2-q4_k_m.gguf` ⭐ | **`Q4_K_M`** | **`22.22 MiB`** | **`0.994488`** | **`65.2 MiB`** | `24.5 ms` | **`68.97`** | **`68.05`** | `95.08%` |
| `lite-embed-edge-v2-q4_0.gguf` | **`Q4_0`** | **`19.35 MiB`** | `0.977307` | `70.7 MiB` | **`18.7 ms`** | **`68.74`** | `67.64` | **`95.22%`** |

- **Why `Q4_0` (`19.35 MiB`) holds `68.74` (`-0.30` vs `F16`) despite `0.9773` raw cosine:** Our checkpoint was trained with **Block-32 INT4 QAT (`FakeQuantBlock4BitSTE`, `block_size=32`)**, matching `Q4_0`'s exact Block-32 quantization grid (`72/72` Transformer linear matrices = `100%` of compute FLOPs in `Q4_0`, plus `token_embd` in `Q8_0`). As a result, `Q4_0` is simultaneously the **smallest (`19.35 MiB`)**, **fastest on 1 CPU thread (`18.7 ms`)**, achieves the **highest `NanoMSMARCO_pt` (`55.48`)** and **highest internal 720-sample retention (`95.22%`)**, and retains `99.94%` of `470 MiB` `intfloat/multilingual-e5-small` (`68.78`).
- **Why `Q4_K_M` (`22.22 MiB`) jumps to `0.9945` cosine and `68.97` MTEB-14 — and why it is slower than `Q8_0` (`24.5 ms` vs `22.0 ms`):** Because `hidden_size=384` is divisible by `32` but not by `256` (required by `Q4_K` super-blocks), only `6/72` Transformer linear matrices (`16.7%` of FLOPs) stay in `Q4_K`; **`54/72` (`62.5%` of FLOPs) fall back to `Q5_0`**, `6/72` (`16.7%`) to `Q6_K`, and `6/72` (`4.2%`) to `Q8_0`. This yields near-`F16` accuracy (`-0.07`) at `2.4×` smaller size and lowest HTTP RSS (`65.2 MiB`), at the cost of extra bit-unpacking in AVX2 `vec_dot` kernels (measured below).

Full SHA-256 checksums and 95-probe audit reports are in `gguf_manifest.json`.

## Latency Dispersion & Dequantization Kernel Audit (`1T`, `BS=1`)

Measured with [`public_resource_profiler.py`](https://github.com/arthurhdr/lite-embedding-agent/blob/main/lab/src/lite_lab/eval/public_resource_profiler.py) and [`public_mteb_benchmark.yaml`](https://github.com/arthurhdr/lite-embedding-agent/blob/main/configs/public_mteb_benchmark.yaml) on **AMD Ryzen 5 PRO 4650U** (Zen 2, `AVX2 + FMA + F16C`, no `AVX-VNNI` / `AVX-512`, `L2 = 3 MiB`, `L3 = 8 MiB`), `llama-server b13733`, `-t 1`, `BS=1` (`5` warmups + `30` timed runs cycling `6` prompts of `15–28` tokens), validated across **4 balanced Latin-square rounds**:

| Quant | Compute Linear Matrices (`72` layers = `100%` FLOPs) | Harness 30-Run Mixed (`15–28` tok) `mean ± std` (`min–max`) | Fixed `15`-tok Prompt (`n=80`) `p50` / `mean ± std` (`min–max`) | Fixed `88`-tok Prompt (`n=40`) `p50` / `mean ± std` (`min–max`) |
| :--- | :--- | :---: | :---: | :---: |
| **`Q4_0`** (`19.35 MiB`) | `72/72` `Q4_0` *(100% block-32)* | `20.36 ± 3.96 ms` (`15.72–30.43`) | **`17.73 ms`** *(min `15.98`)* | **`69.35 ms`** *(min `67.02`)* |
| **`Q8_0`** (`29.47 MiB`) | `72/72` `Q8_0` *(100% block-32)* | `22.80 ± 3.92 ms` (`17.33–29.31`) | **`18.24 ms`** / `18.27 ± 0.75` (`17.02–21.81`) | **`77.57 ms`** / `77.99 ± 1.91` (**`75.76–84.24`**) |
| **`Q4_K_M`** (`22.22 MiB`) | **`54` `Q5_0` (`62.5%`) + `6` `Q6_K` (`16.7%`) + `6` `Q8_0` (`4.2%`) + `6` `Q4_K` (`16.7%`)** | `25.41 ± 4.42 ms` (`19.37–32.49`) | `20.05 ms` / `20.18 ± 0.98` (`18.95–26.48`) | `88.33 ms` / `88.25 ± 1.84` (**`85.72–92.42`**) |
| **`F16`** (`54.08 MiB`) | `72/72` `F16` | `27.46 ± 4.86 ms` (`21.02–36.04`) | `22.06 ms` / `22.33 ± 1.33` (`20.50–26.51`) | `94.88 ms` / `96.03 ± 3.49` (`92.72–105.61`) |

- **Why the raw 30-run `std` (`~3.9–4.9 ms`) is wider than actual runtime noise:** The 30 runs cycle `5×` across `6` prompts of different lengths (`15, 17, 21, 18, 28, 25` tokens). Removing prompt-length variance (paired per-prompt `n=20` and fixed prompts) shrinks runtime `std` to `0.75–1.91 ms` and confirms **`Q4_K_M > Q8_0` on 6/6 prompts (`t = 6.61` to `13.84`)**, scaling linearly with sequence length (`+1.89 ms` @ `15` tok → `+4.28 ms` @ `28` tok → `+10.75 ms` @ `88` tok, with **zero overlap** at `88` tokens: `max(Q8_0) = 84.24 ms < min(Q4_K_M) = 85.72 ms`).
- **Root cause:** Per-layer matrices (`101–405 KiB`) stay cache-resident in L2/L3 across all `T` tokens of the encoder forward pass, making execution **compute/dequant-bound rather than DRAM-bandwidth-bound**. On AVX2 (without AVX-VNNI/AVX-512), `Q8_0` and `Q4_0` execute direct block-32 dot products, whereas `Q5_0` (`62.5%` of `Q4_K_M` FLOPs) and `Q6_K` (`16.7%`) pay extra bit-unpacking cycles to recombine split high-bit planes (`qh` / `4+2` bits). Choose **`Q4_0`** for minimum latency (`18.7 ms`) & disk (`19.35 MiB`), **`Q4_K_M`** for lowest HTTP RSS (`65.2 MiB`) & peak 4-bit MTEB quality (`68.97`, `128d: 68.05`), or **`Q8_0`** when you want `22.0 ms` latency with `69.01` accuracy.

## Full GGUF Matryoshka (`384d → 256d → 128d → 64d`) Curve on MTEB v2 (14 Subsets)

Client-side truncation (`v[:d] / max(||v[:d]||_2, 1e-12)`) evaluated on exact `llama-server --embedding` outputs (`mteb==2.28.16`, zero contamination):

| Quant | `384d` (Native) | `256d` MRL | `128d` MRL | `64d` MRL | Δ (`384d → 128d`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`F16` (`54.08 MiB`)** | **`69.04`** | — | `67.91` | — | `-1.13` |
| **`Q8_0` (`29.47 MiB`)** | **`69.01`** | `68.86` | `67.90` | `64.18` | `-1.11` |
| **`Q4_K_M` (`22.22 MiB`)** ⭐ | **`68.97`** | **`68.85`** *(> e5-small!)* | **`68.05`** *(> Granite!)* | **`64.13`** *(> mMiniLM!)* | **`-0.92`** |
| **`Q4_0` (`19.35 MiB`)** | **`68.74`** | `68.59` | `67.64` *(> Granite!)* | `63.76` *(> mMiniLM!)* | `-1.10` |
| *Ref: ONNX INT4 b32 (`18.62 MiB`)* | `68.69` | `68.65` | `67.67` | `63.91` | `-1.02` |

> Even sliced to **`256d`**, `Q4_K_M` (`68.85`) still outperforms `470 MiB` `multilingual-e5-small` (`68.78`). Sliced to **`128d`**, **all 4 GGUFs (`67.64–68.05`)** beat `217.6 MiB` `ibm-granite/granite-embedding-107m-multilingual` (`67.26`), and at **`64d`**, all beat `476.4 MiB` `paraphrase-multilingual-MiniLM-L12-v2` (`62.27`).

## Usage

> **Important Prompt Convention (E5-style):** Prefix queries/STS/classification texts with `"query: "` and corpus passages/documents with `"passage: "` for optimal retrieval and STS accuracy.

### 1. Ollama (One Command)
```bash
ollama pull hf.co/{ns}/lite-embed-edge-v2-GGUF:Q4_K_M

curl http://localhost:11434/api/embed -d '{{
  "model": "hf.co/{ns}/lite-embed-edge-v2-GGUF:Q4_K_M",
  "input": [
    "query: apagar as luzes do escritório",
    "passage: Turn off the office lights"
  ]
}}'
```

### 2. `llama.cpp` (`llama-server` OpenAI `/v1/embeddings` API)
```bash
llama-server \
  -hf {ns}/lite-embed-edge-v2-GGUF:Q4_K_M \
  --embedding \
  --pooling mean \
  --embd-normalize 2 \
  --port 8080

curl http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{{"input": "query: apagar as luzes do escritório"}}'
```

### 3. Matryoshka Dimension Truncation (`384 -> 256 / 128 / 64`)
Slice the returned `384d` vector to the first `d` dimensions (`256`, `128`, or `64`) and L2-normalize:
```python
import numpy as np
v128 = v[:128] / max(np.linalg.norm(v[:128]), 1e-12)
```

## Public MTEB v2 Leaderboard (14 Official Subsets, Zero Contamination)

| Model | License | Disk | PT Avg (6) | XL PT↔EN (2) | EN BEIR (3) | Short-7 | **Overall (14)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lite-embed-edge-v2-f16.gguf` (384d)** | **`Apache-2.0`** | `54.1 MiB` | **`71.73`** | **`87.29`** | **`46.32`** | **`72.87`** | **`69.04`** |
| **`lite-embed-edge-v2-q8_0.gguf` (384d)** | **`Apache-2.0`** | `29.5 MiB` | `71.67` | `87.21` | **`46.34`** | `72.85` | **`69.01`** |
| **`lite-embed-edge-v2-q4_k_m.gguf` (384d)** ⭐ | **`Apache-2.0`** | **`22.2 MiB`** | **`71.70`** | **`87.27`** | **`46.09`** | **`72.80`** | **`68.97`** |
| `intfloat/multilingual-e5-small` (FP32) | `MIT` | `470.0 MiB` | `72.06` | `87.17` | `45.96` | `72.31` | `68.78` |
| **`lite-embed-edge-v2-q4_0.gguf` (384d)** | **`Apache-2.0`** | **`19.4 MiB`** | `71.58` | `86.49` | `45.97` | `72.44` | **`68.74`** |
| [`{ns}/lite-embed-edge-v2` ONNX INT4 (384d)](https://huggingface.co/{ns}/lite-embed-edge-v2) | `Apache-2.0` | `18.6 MiB` | `71.54` | `86.70` | `45.79` | `72.41` | `68.69` |
| **`lite-embed-edge-v2-q4_k_m.gguf` (128d MRL)** | **`Apache-2.0`** | **`22.2 MiB`** | `71.50` | `85.44` | `44.20` | `72.41` | **`68.05`** |
| `ibm-granite/granite-embedding-107m` | `Apache-2.0` | `217.6 MiB` | `67.96` | `88.68` | `47.01` | `69.02` | `67.26` |
| `paraphrase-multilingual-MiniLM-L12-v2` | `Apache-2.0` | `476.4 MiB` | `66.77` | `80.84` | `29.01` | `72.90` | `62.27` |

## License
Released under the **Apache-2.0 License**. See [`{ns}/lite-embed-edge-v2`](https://huggingface.co/{ns}/lite-embed-edge-v2) and the [GitHub repository](https://github.com/arthurhdr/lite-embedding-agent) for full training code, ONNX INT4/INT8 bundles, and Rust `core-rs` CLI/SDK.
"""


def _edge_model_card(ns: str) -> str:
    return f"""---
license: gemma
license_name: gemma
license_link: https://ai.google.dev/gemma/terms
language:
  - pt
  - en
pipeline_tag: sentence-similarity
library_name: onnx
base_model:
  - google/embeddinggemma-300m
  - intfloat/multilingual-e5-small
tags:
  - embeddings
  - edge-ai
  - onnx
  - int4
  - int8
  - matryoshka
  - knowledge-distillation
  - rust
  - offline
  - portuguese
  - english
---

# lite-embed-edge-v1 (Tier 2 — `T2-RS-I4-128-V3`)

> **Newer Generation Available:** For most users, we recommend **[`{ns}/lite-embed-edge-v2`](https://huggingface.co/{ns}/lite-embed-edge-v2)** (**100% Apache-2.0 license**, `18.6 MiB` ONNX INT4 / `22.2 MiB` [GGUF](https://huggingface.co/{ns}/lite-embed-edge-v2-GGUF), `40.0 MiB` RAM, `384d/256d/128d/64d` MRL, **`+4.14` to `+4.42` higher MTEB v2 Overall-14 (`68.69–68.97`)** and **`+9.07` higher EN BEIR**). `edge-v1` remains maintained here for backward reproducibility (`edge-v1-int4`).

**17.2 MiB offline bilingual (PT-BR & EN) semantic embedding model running in 34.7 MiB RAM (`64 MB` hard-cap container, zero swap) with `93.82%` composite retention and `98.07%` Mean Recall@5 vs. `google/embeddinggemma-300m`.**

Part of the [**lite-embedding-agent**](https://github.com/arthurhdr/lite-embedding-agent) three-tier compression suite.

![Pareto Frontier](assets/pareto_ram_quality.svg)

## Highlights

- **Tiny Footprint:** **`17.20 MiB`** complete bundle (`int4/`, `70.4×` smaller than `google/embeddinggemma-300m` FP32).
- **Runs in `64 MB` RAM (Zero Swap):** Measured **`34.71 MiB` cgroup peak** in a zero-Python Rust container (`0.5 vCPU`, `64 MB` hard cap).
- **143× Faster Tokenizer Cold-Start:** Pruned `10,240`-token PT-BR/EN/CLI Unigram vocabulary (`0.63 MiB`, `11.0 ms` load in Rust vs. `1,576 ms` for 262k BPE).
- **Matryoshka `128d` & `64d`:** `128d INT8` (`128 B/vec`, `24×` smaller) retains `93.82%` composite / `98.07%` Mean R@5; `64d INT8` (`64 B/vec`, `48×` smaller) retains `95.66%` Mean R@5.
- **Bit-Exact Python ↔ Rust Parity:** `mean_cos = 1.00000000`, `min_cos = 0.99999995`, `0 / 12,800` bit diffs across 100 adversarial probes.

## Measured Benchmarks (`1 Thread`, `BS=1`, Zero-Swap Docker `cgroups`)

| Variant | Folder | Disk | Peak RAM (`64M` cap) | Cold-Start (`1T`) | Warm `p50` (`1T`) | IOT `R@1`/`R@5` | CLI `NDCG@10`/`R@5` | RAG `NDCG@10`/`R@5` | STS ($\rho$) | Composite Ret. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE-00` (`embeddinggemma-300m`) | — | `1,210.8 MiB` | `1,639.5 MiB` | `7,911.4 ms` | `128.3 ms` | `91.5% / 99.5%` | `96.3% / 97.5%` | `98.7% / 100.0%` | `88.79` | `100.0%` |
| **`T2-RS-I4-128-V3` (Recommended)** | `int4/` | **`17.2 MiB`** | **`34.7 MiB`** | **`83.2 ms`** | `15.7 ms` | **`82.5% / 98.0%`** | **`89.7% / 94.4%`** | **`94.0% / 98.9%`** | **`85.83`** | **`93.82%`** |
| `T2-RS-I4-64-V3` (MRL `64d`, `64 B`) | `int4/` | **`17.2 MiB`** | **`34.7 MiB`** | **`83.2 ms`** | `15.7 ms` | `75.0% / 95.5%` | `84.6% / 92.5%` | `90.1% / 96.1%` | `82.65` | `88.56%` |
| **`T2-RS-I8-128-V3` (Sub-9ms Speed)** | `int8/` | `26.2 MiB` | `45.6 MiB` | `84.6 ms` | **`8.1 ms`** | `82.5% / 97.5%` | `88.1% / 94.4%` | `92.9% / 98.3%` | `85.43` | `92.99%` |

Evaluated on [`{ns}/lite-embed-bench-pt-en`](https://huggingface.co/datasets/{ns}/lite-embed-bench-pt-en) (`720` samples, zero overlap with training data).

## External Public Benchmark (MTEB v2 / BEIR / MASSIVE vs. 9 Market Baselines)

Evaluated on **12 official MTEB v2 tasks (`14` subsets, `Tatoeba` excluded for strict zero contamination)** using official per-model prompts and unified local 1-thread CPU resource profiling (`mteb==2.28.16`):

![Public MTEB v2 Pareto Frontier](assets/mteb_public_pareto.svg)

| Model | License | Disk | Peak RSS (`1T`) | Cold-Start (`1T`) | Warm `p50` | PT Avg (6) | XL PT↔EN (2) | EN BEIR (3) | Short-7 Avg | **Overall (14)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` | `Gemma` | `1,210.8 MiB` | `1,226.6 MiB` | `8,095 ms` | `156.0 ms` | `78.65` | `95.58` | `60.67` | `82.72` | `78.86` |
| [`{ns}/lite-embed-core-v1`](https://huggingface.co/{ns}/lite-embed-core-v1) (`INT4 256d`) | `Gemma` | `240.4 MiB` | `356.3 MiB` *(Rust)* | `1,665 ms` | `63.3 ms` | `77.25` | `92.97` | `58.29` | `82.01` | `77.27` |
| `intfloat/multilingual-e5-small` | `MIT` | `470.0 MiB` | `981.4 MiB` | `8,260 ms` | `33.7 ms` | `72.06` | `87.17` | `45.96` | `72.31` | `68.78` |
| `ibm-granite/granite-embedding-107m-multilingual` | `Apache-2.0` | `217.6 MiB` | `946.5 MiB` | `7,685 ms` | `54.4 ms` | `67.96` | `88.68` | `47.01` | `69.02` | `67.26` |
| **`lite-embed-edge-v1 (INT4 128d)`** ⭐ | `MIT + Gemma` | **`17.2 MiB`** | **`34.7 MiB`** *(Rust)* | **`83.2 ms`** | `15.7 ms` | **`69.37`** | **`80.07`** | `36.72` | **`72.80`** | **`64.55`** |
| **`lite-embed-edge-v1 (INT8 128d)`** | `MIT + Gemma` | `26.2 MiB` | **`45.6 MiB`** *(Rust)* | **`84.6 ms`** | **`8.1 ms`** | `68.72` | `79.42` | `35.44` | **`72.50`** | **`63.86`** |
| `paraphrase-multilingual-MiniLM-L12-v2` | `Apache-2.0` | `476.4 MiB` | `917.4 MiB` | `7,037 ms` | `30.3 ms` | `66.77` | `80.84` | `29.01` | `72.90` | `62.27` |
| **`lite-embed-edge-v1 (INT4 64d MRL)`** | `MIT + Gemma` | **`17.2 MiB`** | **`34.7 MiB`** *(Rust)* | **`83.2 ms`** | `15.7 ms` | `66.58` | `69.68` | `29.69` | `70.32` | **`59.65`** |
| `BAAI/bge-small-en-v1.5 (EN)` | `MIT` | `128.2 MiB` | `682.7 MiB` | `5,874 ms` | `35.8 ms` | `54.57` | `51.22` | `54.87` | `65.78` | `59.49` |
| `static-similarity-mrl-multilingual-v1` | `Apache-2.0` | `416.1 MiB` | `952.9 MiB` | `4,911 ms` | `0.3 ms` | `58.52` | `70.83` | `38.82` | `65.57` | `58.71` |
| `all-MiniLM-L6-v2 (EN)` | `Apache-2.0` | `87.4 MiB` | `627.1 MiB` | `6,025 ms` | `16.4 ms` | `50.27` | `43.77` | `48.80` | `64.06` | `54.61` |
| `minishlab/potion-multilingual-128M` | `MIT` | `512.5 MiB` | `2,438.1 MiB` | `6,369 ms` | `0.03 ms` | `53.90` | `64.30` | `34.20` | `60.76` | `53.84` |
| `snowflake-arctic-embed-xs (EN)` | `Apache-2.0` | `87.0 MiB` | `606.1 MiB` | `5,957 ms` | `20.3 ms` | `50.08` | `46.84` | `49.42` | `58.60` | `53.09` |

- **Key Takeaways:** At `17.2 MiB` disk and `34.7 MiB` RAM, `lite-embed-edge-v1 (INT4 128d)` outperforms its own `470 MiB` initialization backbone (`multilingual-e5-small`) on **7 of 14 public MTEB subsets** and on `Short-7` (`72.80` vs. `72.31`) at `27×` smaller disk, `28×` less RAM, and `99×` faster cold-start; beats `granite-107m-multilingual` on Portuguese (`69.37` vs. `67.96`); and outperforms static lookup baselines (`+5.84` vs. `static-similarity-mrl-multilingual-v1`, `+10.71` vs. `potion-multilingual-128M` at `70×` less RAM).
- **Known Limitation:** Trails `470 MiB` multilingual transformers on rare-term English biomedical BEIR (`NFCorpus = 18.16`) due to `10.2k` PT/EN/CLI vocabulary pruning. Full 14-subset per-task breakdown in [`BENCHMARK.md §6`](https://github.com/arthurhdr/lite-embedding-agent/blob/main/BENCHMARK.md).

## Quickstart

### Rust Zero-Python CLI (`lite-embed`)
```bash
hf download {ns}/lite-embed-edge-v1 --include "int4/*" --local-dir ./lite-edge
lite-embed encode --model-dir ./lite-edge/int4 --dim 128 --format i8 "apagar as luzes do escritório"
```

### Pure Python ONNX Runtime (Zero PyTorch)
```python
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

tok = Tokenizer.from_file("lite-edge/int4/tokenizer.json")
tok.enable_truncation(max_length=256)
tok.enable_padding(pad_id=1, pad_token="<pad>")
sess = ort.InferenceSession("lite-edge/int4/model.onnx", providers=["CPUExecutionProvider"])

def encode(texts, prefix="query: "):
    encs = tok.encode_batch([prefix + t for t in texts])
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    return sess.run(["sentence_embedding"], {{"input_ids": ids, "attention_mask": mask}})[0]

q = encode(["apagar as luzes do escritório"], prefix="query: ")
d = encode(["Turn off the office lights completely"], prefix="passage: ")
print("Cosine:", float((q @ d.T)[0, 0]))
```

## Training & Distillation Summary
- **Student Backbone:** 12 intact Transformer layers initialized from `intfloat/multilingual-e5-small` (MIT), Unigram vocabulary pruned `250k -> 10,240`, `384 -> 128` head initialized via closed-form Ridge Procrustes alignment.
- **Teacher:** Frozen `google/embeddinggemma-300m` (`256d` prefix).
- **Corpus:** `1,000,000` bilingual PT-BR/EN, technical/CLI, NLI, and RAG pairs (`2,000,000` texts), verified zero-leakage against all 1,025 benchmark strings.
- **Objective:** Paired `KL-Ranking (τ=0.05)` + `Cosine` + `Relational MSE` + `MRL 64d` prefix supervision.

## License & Attribution
Student backbone initialized from `intfloat/multilingual-e5-small` (MIT License) and distilled using outputs generated by `google/embeddinggemma-300m`. Gemma is provided under and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). See `NOTICE` and `MODEL_LICENSE_NOTICE.md`.
"""


def _mcu_model_card(ns: str) -> str:
    return f"""---
license: gemma
license_name: gemma
license_link: https://ai.google.dev/gemma/terms
language:
  - pt
  - en
pipeline_tag: feature-extraction
base_model: google/embeddinggemma-300m
tags:
  - esp32
  - tinyml
  - embedded-ml
  - c11
  - int8
  - zero-malloc
  - zero-fpu
  - edge-ai
  - portuguese
  - english
---

# lite-embed-mcu-v1 (Tier 3 — `T3-MCU-64` for ESP32)

**Zero-`malloc`, zero-FPU, dictionary-free static C11 semantic embedding model for ESP32 / ESP32-S3 / ESP32-C3 microcontrollers: `537 KB` Flash, `1.4 KB` static SRAM, `Max Abs Diff == 0` bit-exact integer parity.**

Part of the [**lite-embedding-agent**](https://github.com/arthurhdr/lite-embedding-agent) three-tier suite (C11 runtime in `runtime/mcu-esp32/`).

## Hardware Budget & Measured Metrics

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Flash Weights (`.rodata`)** | **`537.06 KB`** | Fits inside standard 4 MB ESP32 Flash without PSRAM (`2,308×` smaller than `BASE-00`) |
| **C11 Engine Code (`.text`)** | **`7.57 KB`** | `0 B` `.data`, `0 B` `.bss`, zero `malloc`/`free`/`libm` symbols (`nm -u`) |
| **Static SRAM (`arena_buf`)** | **`1,400 bytes` (`1.37 KB`)** | `250×` below the `< 350 KB` ESP32 SRAM budget |
| **Host Latency (`gcc -O3`)** | **`8.17 µs`** | Sub-millisecond estimated on ESP32 @ 240 MHz |
| **Vector Size** | **`64 B` (`INT8`) / `8 B` (`1-bit`)** | `48×` / `384×` index compression vs. `768d FP32` |
| **Bit-Exact Parity (`100` probes)** | **`Max Abs Diff == 0`** | Verified under GCC 16 & Clang `-fsanitize=address,undefined` (`0` bit mismatches) |
| **`IOT-INTENT` (`40` intents)** | **`R@5 = 80.50%`**, `R@3 = 75.5%`, `R@1 = 54.5%` | `6/6` cross-lingual PT-BR→EN smart-home routing in ESP-IDF demo |
| **External Public MTEB v2 (`Short-7`)** | **`49.22`** *(avg across 7 official tasks)* | `Assin2RTE 62.46`, `SICK-BR 54.88`, `STSB 51.52`, `Assin2STS 50.74`, `Banking77 45.18`, `Massive EN 40.48`, `Massive PT 39.29` |

## Files Included
- `lite_mcu_weights.bin`: Immutable 64-byte header + INT8 weight blob (`LMCU` v1 format).
- `lite_mcu_weights.h`: Ready-to-`#include` C11 `static const uint8_t lite_mcu_weights_blob[]` array for ESP-IDF `.rodata`.
- `parity_golden_100.bin`: 100-probe deterministic integer reference fixture for `make test-san`.
- `model_manifest.json`: Immutable SHA256 metadata.

## Usage in C11 / ESP-IDF
```c
#include "lite_mcu.h"
#include "lite_mcu_weights.h"

static uint8_t s_arena[LITE_MCU_DEFAULT_ARENA_BYTES]; // 2 KB static SRAM
static int8_t  s_vec[64];

lite_mcu_ctx_t ctx = {{ lite_mcu_weights_blob, s_arena, sizeof(s_arena), 0 }};
lite_mcu_init(&ctx);
lite_mcu_encode_i8(&ctx, "apagar as luzes do escritorio agora", s_vec);
```

See the full ESP-IDF project at [`runtime/mcu-esp32/examples/esp32_iot_router/`](https://github.com/arthurhdr/lite-embedding-agent/tree/main/runtime/mcu-esp32/examples/esp32_iot_router) and benchmark dataset [`{ns}/lite-embed-bench-pt-en`](https://huggingface.co/datasets/{ns}/lite-embed-bench-pt-en).

## License & Attribution
Runtime source code is Apache-2.0. Model weights were distilled using outputs generated by `google/embeddinggemma-300m`; Gemma is provided under and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
"""


def _core_model_card(ns: str) -> str:
    return f"""---
license: gemma
license_name: gemma
license_link: https://ai.google.dev/gemma/terms
language:
  - pt
  - en
pipeline_tag: sentence-similarity
library_name: onnx
base_model: google/embeddinggemma-300m
tags:
  - embeddings
  - onnx
  - int4
  - int8
  - matryoshka
  - rust
  - offline
---

# lite-embed-core-v1 (Tier 1 — Quantized `embeddinggemma-300m` ONNX)

**Full-pipeline ONNX (`Transformer -> Masked Mean Pooling -> 2_Dense -> 3_Dense -> L2 Norm`) with external-data `mmap` quantization of [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m), retaining `98.59%` composite quality (`99.62%` Mean Recall@5) in `240.4 MiB` disk and `356.3 MiB` RAM inside a `512 MB` zero-swap Rust container.**

Part of the [**lite-embedding-agent**](https://github.com/arthurhdr/lite-embedding-agent) three-tier suite.

## Measured Benchmarks (`1 Thread`, `BS=1`, `512 MB` Zero-Swap Docker `cgroups`)

| Variant | Folder | Disk | Peak RAM (Rust `core-rs`) | Warm `p50` (`1T`) | Bytes / Vec (`256d INT8`) | Composite Ret. | Mean `R@5` Ret. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE-00` (PyTorch FP32 `768d`) | — | `1,210.8 MiB` | `1,639.5 MiB` *(Py)* | `128.3 ms` | `3,072 B` | `100.0%` | `100.0%` |
| **`T1-RS-I4-256` (Memory Winner)** | `int4/` | **`240.4 MiB`** (`5.0×`) | **`356.3 MiB`** | `90.9 ms` | **`256 B`** (`12×`) | **`98.59%`** | **`99.62%`** |
| **`T1-RS-I8-256` (Speed Winner)** | `int8/` | `335.2 MiB` (`3.6×`) | **`356.1 MiB`** | **`59.6 ms`** | **`256 B`** (`12×`) | `98.50%` | `99.83%` |

- **External Public MTEB v2 (`12` official tasks / `14` subsets, zero contamination):** **`77.27` Overall-14 (`97.98%` retention vs. `google/embeddinggemma-300m` FP32 `78.86`)** — `PT Avg = 77.25`, `Cross-lingual PT↔EN = 92.97`, `EN BEIR = 58.29`, `Short-7 = 82.01` (`+8.49` over `multilingual-e5-small` at half the disk size, `+10.01` over `granite-107m-multilingual`). See [`BENCHMARK.md §6`](https://github.com/arthurhdr/lite-embedding-agent/blob/main/BENCHMARK.md).
- **Python ORT ↔ Rust `core-rs` Parity (`int4/`):** `mean_cos = 1.00000000`, `min_cos = 0.99999995`, `i8_max_abs_diff = 0`, `0 / 25,600` bit diffs across 100 probes.
- For tighter RAM (`64 MB`) and sub-100ms cold-start, see Tier 2 **[`{ns}/lite-embed-edge-v1`](https://huggingface.co/{ns}/lite-embed-edge-v1)** (`17.2 MiB`).

## Quickstart (`lite-embed`)
```bash
hf download {ns}/lite-embed-core-v1 --include "int4/*" --local-dir ./lite-core
lite-embed encode --model-dir ./lite-core/int4 --dim 256 --format i8 "apagar as luzes do escritório"
```

## License & Attribution
Direct ONNX quantized derivative of `google/embeddinggemma-300m`. Gemma is provided under and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). See `NOTICE` and `MODEL_LICENSE_NOTICE.md`.
"""


def _dataset_card(ns: str) -> str:
    return f"""---
license: cc-by-4.0
language:
  - pt
  - en
task_categories:
  - feature-extraction
  - text-retrieval
  - sentence-similarity
tags:
  - embeddings
  - benchmark
  - iot
  - cli
  - rag
  - portuguese
  - english
  - cross-lingual
---

# lite-embed-bench-pt-en (v1.0.0)

**SHA256-locked bilingual (Brazilian Portuguese + English + cross-lingual) evaluation suite (`720` samples) designed for offline edge, IoT, CLI, and personal RAG embedding systems.**

Official benchmark dataset for [**lite-embedding-agent**](https://github.com/arthurhdr/lite-embedding-agent).

## Domains & Files

| Domain | Queries / Pairs | Corpus | Primary Metrics | Files |
| :--- | :---: | :---: | :--- | :--- |
| **`IOT-INTENT`** | `200` | `40` | `Recall@1`, `Recall@5`, `Top1-Top2 Margin` | `iot_intents_pt_en.jsonl`, `iot_intents_corpus.jsonl` |
| **`CLI-SCRIPT`** | `160` | `40` | `NDCG@10`, `Recall@5` | `cli_scripting_pt_en.jsonl`, `cli_scripting_corpus.jsonl` |
| **`LOCAL-RAG`** | `180` | `45` | `NDCG@10`, `Recall@5` | `personal_rag_pt_en.jsonl`, `personal_rag_corpus.jsonl` |
| **`STS-CONTROL`** | `180` | — | `Spearman ρ × 100` (`pt-pt`, `en-en`, `pt-en`) | `sts_sanity_pt_en.jsonl` |
| **Integrity** | — | — | SHA256 checksums for every JSONL file | `manifest.json` |

## Official Reference Leaderboard

| Model | Disk | Peak RAM | IOT `R@1`/`R@5` | CLI `NDCG@10`/`R@5` | RAG `NDCG@10`/`R@5` | STS ($\rho$) | Composite Ret. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` (`BASE-00`) | `1,210.8 MiB` | `1,639.5 MiB` | `91.5% / 99.5%` | `96.3% / 97.5%` | `98.7% / 100.0%` | `88.79` | `100.0%` |
| [`{ns}/lite-embed-core-v1`](https://huggingface.co/{ns}/lite-embed-core-v1) (`T1-RS-I4-256`) | `240.4 MiB` | `356.3 MiB` | `88.0% / 99.5%` | `95.1% / 97.5%` | `97.9% / 99.4%` | `88.99` | `98.59%` |
| [`{ns}/lite-embed-edge-v1`](https://huggingface.co/{ns}/lite-embed-edge-v1) (`T2-RS-I4-128-V3`) | `17.2 MiB` | `34.7 MiB` | `82.5% / 98.0%` | `89.7% / 94.4%` | `94.0% / 98.9%` | `85.83` | `93.82%` |
| [`{ns}/lite-embed-mcu-v1`](https://huggingface.co/{ns}/lite-embed-mcu-v1) (`T3-MCU-64`) | `537 KB` | `1.4 KB` | `54.5% / 80.5%` | `44.4% / 52.5%` | `41.2% / 48.9%` | `46.63` | `80.9%` *(IOT R@5)* |

## License
Distributed under **CC-BY-4.0**.
"""


def _upload_common_notices(api: HfApi, repo_id: str, repo_type: str) -> None:
    for fname in ("NOTICE", "MODEL_LICENSE_NOTICE.md"):
        fpath = REPO_ROOT / fname
        if fpath.is_file():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message=f"Add {fname}",
            )


def _upload_mit_notices(api: HfApi, repo_id: str, repo_type: str) -> None:
    for fname in ("NOTICE", "MODEL_LICENSE_NOTICE.md"):
        fpath = REPO_ROOT / fname
        if fpath.is_file():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type=repo_type,
                commit_message=f"Add {fname}",
            )


def publish_all(
    *,
    dry_run: bool = False,
    cards_only: bool = False,
    only_edge_v2: bool = False,
) -> None:
    token = _load_hf_token()
    api = HfApi(token=token)
    who = api.whoami()
    ns = str(who["name"])
    print(f"[publish_hf] Authenticated as Hugging Face user: {ns}", file=sys.stderr, flush=True)

    repos = [
        (f"{ns}/lite-embed-edge-v2", "model"),
        (f"{ns}/lite-embed-edge-v2-GGUF", "model"),
        (f"{ns}/lite-embed-edge-v1", "model"),
        (f"{ns}/lite-embed-mcu-v1", "model"),
        (f"{ns}/lite-embed-core-v1", "model"),
        (f"{ns}/lite-embed-bench-pt-en", "dataset"),
    ]
    if dry_run:
        print("[publish_hf] DRY RUN — would publish:", repos, file=sys.stderr)
        return

    # 0. Tier 2 Edge v2 (`lite-embed-edge-v2`, Apache-2.0 — ONNX + HF/SentenceTransformers)
    edge_v2_id = f"{ns}/lite-embed-edge-v2"
    api.create_repo(edge_v2_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=_edge_v2_model_card(ns).encode("utf-8"),
        path_in_repo="README.md",
        repo_id=edge_v2_id,
        repo_type="model",
        commit_message="Upload Tier 2 Edge v2 (Apache-2.0, Multi-Teacher + WiSE-FT + QAT) Model Card",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "docs/assets/mteb_public_pareto.svg"),
        path_in_repo="assets/mteb_public_pareto.svg",
        repo_id=edge_v2_id,
        repo_type="model",
        commit_message="Update external public MTEB v2 Pareto Frontier SVG chart",
    )
    _upload_mit_notices(api, edge_v2_id, "model")
    if not cards_only:
        hf_root_dir = REPO_ROOT / "artifacts/models/edge_v2_hf"
        if hf_root_dir.is_dir():
            print(
                f"[publish_hf] Uploading HF/SentenceTransformers root -> {edge_v2_id}...",
                file=sys.stderr,
                flush=True,
            )
            api.upload_folder(
                folder_path=str(hf_root_dir),
                path_in_repo="",
                repo_id=edge_v2_id,
                repo_type="model",
                ignore_patterns=["README.md"],
                commit_message="Upload native 384d SentenceTransformers / HF Safetensors weights & dual tokenizer",
            )
        for sub, local_dir in (
            ("int4", REPO_ROOT / "artifacts/models/edge_v2_int4"),
            ("int8", REPO_ROOT / "artifacts/models/edge_v2_int8"),
            ("fp32", REPO_ROOT / "artifacts/models/edge_v2_fp32"),
        ):
            print(f"[publish_hf] Uploading {edge_v2_id}/{sub}...", file=sys.stderr, flush=True)
            api.upload_folder(
                folder_path=str(local_dir),
                path_in_repo=sub,
                repo_id=edge_v2_id,
                repo_type="model",
                commit_message=f"Upload Tier 2 Edge v2 (Apache-2.0, 384d QAT) {sub} ONNX bundle",
            )

    # 0b. Dedicated GGUF repo (`lite-embed-edge-v2-GGUF`, Apache-2.0 — Ollama & llama.cpp)
    gguf_id = f"{ns}/lite-embed-edge-v2-GGUF"
    api.create_repo(gguf_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=_edge_v2_gguf_model_card(ns).encode("utf-8"),
        path_in_repo="README.md",
        repo_id=gguf_id,
        repo_type="model",
        commit_message="Upload lite-embed-edge-v2-GGUF (Apache-2.0, Ollama/llama.cpp) Model Card",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "docs/assets/mteb_public_pareto.svg"),
        path_in_repo="assets/mteb_public_pareto.svg",
        repo_id=gguf_id,
        repo_type="model",
        commit_message="Add external public MTEB v2 Pareto Frontier SVG chart",
    )
    _upload_mit_notices(api, gguf_id, "model")
    if not cards_only:
        gguf_dir = REPO_ROOT / "artifacts/models/edge_v2_gguf"
        print(f"[publish_hf] Uploading GGUF suite -> {gguf_id}...", file=sys.stderr, flush=True)
        api.upload_folder(
            folder_path=str(gguf_dir),
            path_in_repo="",
            repo_id=gguf_id,
            repo_type="model",
            ignore_patterns=["README.md"],
            commit_message="Upload verified F16, Q8_0, Q4_K_M, Q4_0 GGUF suite + gguf_manifest.json",
        )

    # 1. Tier 2 Edge v1 (`lite-embed-edge-v1`)
    edge_id = f"{ns}/lite-embed-edge-v1"
    api.create_repo(edge_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=_edge_model_card(ns).encode("utf-8"),
        path_in_repo="README.md",
        repo_id=edge_id,
        repo_type="model",
        commit_message="Update Tier 2 Edge v1 Model Card with link to MIT edge-v2 and Pareto chart",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "docs/assets/mteb_public_pareto.svg"),
        path_in_repo="assets/mteb_public_pareto.svg",
        repo_id=edge_id,
        repo_type="model",
        commit_message="Update external public MTEB v2 Pareto Frontier SVG chart (includes edge-v2)",
    )
    if not only_edge_v2:
        api.upload_file(
            path_or_fileobj=str(REPO_ROOT / "docs/assets/pareto_ram_quality.svg"),
            path_in_repo="assets/pareto_ram_quality.svg",
            repo_id=edge_id,
            repo_type="model",
            commit_message="Add Pareto Frontier SVG chart",
        )
        _upload_common_notices(api, edge_id, "model")
        if not cards_only:
            for sub, local_dir in (
                ("int4", REPO_ROOT / "artifacts/models/tier2_v3_int4"),
                ("int8", REPO_ROOT / "artifacts/models/tier2_v3_int8"),
                ("fp32", REPO_ROOT / "artifacts/models/tier2_v3_fp32"),
            ):
                print(f"[publish_hf] Uploading {edge_id}/{sub}...", file=sys.stderr, flush=True)
                api.upload_folder(
                    folder_path=str(local_dir),
                    path_in_repo=sub,
                    repo_id=edge_id,
                    repo_type="model",
                    commit_message=f"Upload T2-B v3 {sub} ONNX bundle",
                )

    if not only_edge_v2:
        # 2. Tier 3 MCU (`lite-embed-mcu-v1`)
        mcu_id = f"{ns}/lite-embed-mcu-v1"
        api.create_repo(mcu_id, repo_type="model", exist_ok=True)
        api.upload_file(
            path_or_fileobj=_mcu_model_card(ns).encode("utf-8"),
            path_in_repo="README.md",
            repo_id=mcu_id,
            repo_type="model",
            commit_message="Update Tier 3 MCU v1 Model Card with public MTEB v2 Short-7 metrics",
        )
        _upload_common_notices(api, mcu_id, "model")
        if not cards_only:
            print(f"[publish_hf] Uploading {mcu_id}...", file=sys.stderr, flush=True)
            api.upload_folder(
                folder_path=str(REPO_ROOT / "artifacts/models/tier3_mcu_esp32"),
                repo_id=mcu_id,
                repo_type="model",
                commit_message="Upload T3-MCU-64 static C11 weights, header, and 100-probe golden file",
            )

        # 3. Tier 1 Core (`lite-embed-core-v1`)
        core_id = f"{ns}/lite-embed-core-v1"
        api.create_repo(core_id, repo_type="model", exist_ok=True)
        api.upload_file(
            path_or_fileobj=_core_model_card(ns).encode("utf-8"),
            path_in_repo="README.md",
            repo_id=core_id,
            repo_type="model",
            commit_message="Update Tier 1 Core v1 Model Card with public MTEB v2 metrics",
        )
        api.upload_file(
            path_or_fileobj=str(REPO_ROOT / "docs/assets/mteb_public_pareto.svg"),
            path_in_repo="assets/mteb_public_pareto.svg",
            repo_id=core_id,
            repo_type="model",
            commit_message="Add external public MTEB v2 Pareto Frontier SVG chart",
        )
        _upload_common_notices(api, core_id, "model")
        if not cards_only:
            for sub, local_dir in (
                ("int4", REPO_ROOT / "artifacts/models/embeddinggemma_int4"),
                ("int8", REPO_ROOT / "artifacts/models/embeddinggemma_int8_dyn"),
            ):
                print(f"[publish_hf] Uploading {core_id}/{sub}...", file=sys.stderr, flush=True)
                api.upload_folder(
                    folder_path=str(local_dir),
                    path_in_repo=sub,
                    repo_id=core_id,
                    repo_type="model",
                    commit_message=f"Upload Tier 1 {sub} ONNX bundle",
                )

        # 4. Benchmark Dataset (`lite-embed-bench-pt-en`)
        ds_id = f"{ns}/lite-embed-bench-pt-en"
        api.create_repo(ds_id, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=_dataset_card(ns).encode("utf-8"),
            path_in_repo="README.md",
            repo_id=ds_id,
            repo_type="dataset",
            commit_message="Upload lite-embed-bench-pt-en Dataset Card",
        )
        if not cards_only:
            print(f"[publish_hf] Uploading dataset {ds_id}...", file=sys.stderr, flush=True)
            api.upload_folder(
                folder_path=str(REPO_ROOT / "data/benchmarks"),
                repo_id=ds_id,
                repo_type="dataset",
                commit_message="Upload 720-sample bilingual benchmark suite and SHA256 manifest",
            )
    else:
        # Also refresh Pareto SVG on core-v1
        core_id = f"{ns}/lite-embed-core-v1"
        api.upload_file(
            path_or_fileobj=str(REPO_ROOT / "docs/assets/mteb_public_pareto.svg"),
            path_in_repo="assets/mteb_public_pareto.svg",
            repo_id=core_id,
            repo_type="model",
            commit_message="Update external public MTEB v2 Pareto Frontier SVG chart (includes edge-v2)",
        )

    # 5. Create / update unified Hugging Face Collection
    try:
        col = api.create_collection(
            title="Lite Embedding Agent v0.1",
            namespace=ns,
            description=(
                "Three-tier offline PT-BR/EN semantic embeddings (1.6 GB -> 19 MB MIT Edge v2 -> "
                "537 KB ESP32) and SHA256-locked benchmark suite."
            ),
            exists_ok=True,
        )
        for repo_id, rtype in repos:
            api.add_collection_item(
                collection_slug=col.slug,
                item_id=repo_id,
                item_type=rtype,
                exists_ok=True,
            )
        print(
            f"[publish_hf] Collection ready: https://huggingface.co/collections/{col.slug}",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        print(f"[publish_hf] WARNING: Collection step skipped ({exc})", file=sys.stderr, flush=True)

    print("[publish_hf] PUBLICATION COMPLETED SUCCESSFULLY!", file=sys.stderr, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Publish lite-embedding-agent artifacts to HF Hub."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--cards-only",
        action="store_true",
        help="Refresh README.md cards and SVG charts without re-uploading weight folders.",
    )
    parser.add_argument(
        "--only-edge-v2",
        action="store_true",
        help="Upload lite-embed-edge-v2 weights/card, update v1/core charts, and sync HF Collection.",
    )
    args = parser.parse_args()
    publish_all(dry_run=args.dry_run, cards_only=args.cards_only, only_edge_v2=args.only_edge_v2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
