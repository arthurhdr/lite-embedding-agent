#!/usr/bin/env python3
# ruff: noqa: E501
"""Reproducible Hugging Face Hub publisher for `lite-embedding-agent` v0.1.0.

Creates/updates 4 structured repositories under the authenticated HF namespace (`arthurhdr`):
  1. `lite-embed-edge-v1`   (Tier 2: 17.2 MiB INT4, 26.2 MiB INT8, 99 MiB FP32 + 10.2k tok)
  2. `lite-embed-mcu-v1`    (Tier 3: 537 KB ESP32 C11 static weights, header, 100-probe golden)
  3. `lite-embed-core-v1`   (Tier 1: 240.4 MiB INT4 + 335.2 MiB INT8 ONNX EmbeddingGemma)
  4. `lite-embed-bench-pt-en` (Dataset: 720 bilingual PT-BR/EN samples + SHA256 manifest.json)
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


def publish_all(*, dry_run: bool = False, cards_only: bool = False) -> None:
    token = _load_hf_token()
    api = HfApi(token=token)
    who = api.whoami()
    ns = str(who["name"])
    print(f"[publish_hf] Authenticated as Hugging Face user: {ns}", file=sys.stderr, flush=True)

    repos = [
        (f"{ns}/lite-embed-edge-v1", "model"),
        (f"{ns}/lite-embed-mcu-v1", "model"),
        (f"{ns}/lite-embed-core-v1", "model"),
        (f"{ns}/lite-embed-bench-pt-en", "dataset"),
    ]
    if dry_run:
        print("[publish_hf] DRY RUN — would publish:", repos, file=sys.stderr)
        return

    # 1. Tier 2 Edge (`lite-embed-edge-v1`)
    edge_id = f"{ns}/lite-embed-edge-v1"
    api.create_repo(edge_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=_edge_model_card(ns).encode("utf-8"),
        path_in_repo="README.md",
        repo_id=edge_id,
        repo_type="model",
        commit_message="Upload Tier 2 Edge v1 Model Card",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "docs/assets/pareto_ram_quality.svg"),
        path_in_repo="assets/pareto_ram_quality.svg",
        repo_id=edge_id,
        repo_type="model",
        commit_message="Add Pareto Frontier SVG chart",
    )
    api.upload_file(
        path_or_fileobj=str(REPO_ROOT / "docs/assets/mteb_public_pareto.svg"),
        path_in_repo="assets/mteb_public_pareto.svg",
        repo_id=edge_id,
        repo_type="model",
        commit_message="Add external public MTEB v2 Pareto Frontier SVG chart",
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

    # 5. Create / update unified Hugging Face Collection
    try:
        col = api.create_collection(
            title="Lite Embedding Agent v0.1",
            namespace=ns,
            description=(
                "Three-tier offline PT-BR/EN semantic embeddings (1.6 GB -> 17 MB Edge -> "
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

    print("[publish_hf] ALL 4 REPOSITORIES PUBLISHED SUCCESSFULLY!", file=sys.stderr, flush=True)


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
    args = parser.parse_args()
    publish_all(dry_run=args.dry_run, cards_only=args.cards_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
