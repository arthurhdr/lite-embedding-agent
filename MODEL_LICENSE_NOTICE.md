# Model Licensing & Compliance Notice

`lite-embedding-agent` enforces a strict separation between **source code**, **benchmark datasets**, and **trained/quantized model weights** so downstream engineering teams can evaluate compliance without ambiguity.

| Component | Scope | License / Terms |
| :--- | :--- | :--- |
| **Source Code** | `lab/`, `runtime/core-rs/`, `runtime/mcu-esp32/`, `scripts/`, `configs/` | **Apache License 2.0** ([LICENSE](LICENSE)) |
| **Benchmark Dataset & Technical Report** | `data/benchmarks/`, `docs/paper/` | **CC-BY-4.0** |
| **Tier 1 Weights (`lite-embed-core-v1`)** | Quantized ONNX INT4 / INT8 derivatives of `google/embeddinggemma-300m` | **Gemma Terms of Use** |
| **Tier 2 Weights (`lite-embed-edge-v2` & `lite-embed-edge-v2-GGUF`)** ⭐ | Pure 12-layer `XLMRobertaModel` (`multilingual-e5-small`, MIT) distilled from `BAAI/bge-m3` (MIT) + `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0) + `BAAI/bge-reranker-v2-m3` (Apache-2.0) | **Apache License 2.0 (100% permissive — zero Gemma Terms)** |
| **Tier 2 Legacy Weights (`lite-embed-edge-v1`)** | 12-layer `multilingual-e5-small` (MIT backbone) distilled from `google/embeddinggemma-300m` outputs | **MIT (student backbone) + Gemma Terms of Use (distilled weights)** |
| **Tier 3 Weights (`lite-embed-mcu-v1`)** | Hash-TinyMLP INT8 micro-student distilled from `google/embeddinggemma-300m` outputs | **Apache-2.0 (C11 runtime) + Gemma Terms of Use (distilled weights)** |

## Gemma Terms of Use Notice

Gemma is provided under and subject to the **Gemma Terms of Use** found at <https://ai.google.dev/gemma/terms>.

All model artifacts derived from or distilled using `google/embeddinggemma-300m`:
1. Include this notice and a copy of the `NOTICE` file upon redistribution.
2. Are subject to the **Gemma Prohibited Use Policy** (<https://ai.google.dev/gemma/prohibited_use_policy>).
3. Clearly document all modifications (Matryoshka slicing, PTQ INT8/INT4 quantization, vocabulary pruning, and paired knowledge distillation) inside each artifact's immutable `model_manifest.json`.
