# From 1.6 GB to 1.4 KB SRAM: A Three-Tier Systems & Distillation Blueprint for Offline Bilingual Semantic Embeddings

**Author:** Arthur Hugo da Rosa (`arthurhdr`)  
**Version:** Technical Report `v0.3.0` — December 2026  
**Code:** <https://github.com/arthurhdr/lite-embedding-agent>  
**Models & Dataset:** <https://huggingface.co/arthurhdr>

---

## Abstract

Dense text embedding models achieve strong retrieval accuracy on cloud GPUs, yet their deployment on resource-constrained local hardware—older laptops, Raspberry Pi devices, Unix terminal pipes, and microcontrollers—is blocked by memory ceilings, cold-start latency, and Python runtime overhead rather than pure parameter count. We present **`lite-embedding-agent`**, a reproducible three-tier compression laboratory and zero-Python runtime system derived from `google/embeddinggemma-300m` (`1,210.8 MiB` on disk, `1,639.5 MiB` evaluation Peak RSS, `7,911.4 ms` cold-start) for bilingual Portuguese (PT-BR) and English offline tasks. Under hard-capped zero-swap Linux `cgroups` containers and a 100-probe adversarial numerical parity protocol, we demonstrate:

1. **Tier 1 (`lite-core`, `T1-RS-I4-256`):** Matryoshka truncation (`768d -> 256d`), external-data ONNX `mmap`, block-wise `INT4 b32` weight quantization, and a zero-Python Rust engine (`core-rs`, `#![forbid(unsafe_code)]`) reduce disk footprint by **`5.0×`** (`240.4 MiB`), vector index size by **`12×`** (`256 B/vec`, or `96×` hot RAM via hybrid `1-bit -> INT8` reranking), and memory to **`356.3 MiB`** (`512 MB` container) while retaining **`98.59%`** composite quality (**`99.62%`** Mean Recall@5) with `1.00000000` Python-to-Rust cosine parity.
2. **Tier 2 (`lite-edge`, `T2-RS-I4-128-V3`):** Profiling Tier 1 uncovered that **79–82% of Rust cold-start (`1,184–1,576 ms`)** was spent parsing Gemma 3's `33.5 MB` 262k-token `tokenizer.json`. Combining Unigram vocabulary pruning (`250k -> 10,240` PT-BR/EN/CLI tokens, `0.63 MiB`, `11.0 ms` Rust load = **`143×` faster**), closed-form Ridge Procrustes projection initialization, and 1,000,000-pair knowledge distillation (`KL-Ranking + Cosine + Relational MSE + MRL 64d/128d`) produces a **`17.20 MiB`** (`70.4×` smaller) INT4 model executing stably inside a **`64 MB` zero-swap container (`34.71 MiB` cgroup peak)** at **`83.2 ms` cold-start** and **`15.7 ms` warm p50** (`8.1 ms` in INT8) while retaining **`93.82%`** composite quality (**`98.07%`** Mean Recall@5) and **`1.00000000`** Python-to-Rust parity (`0 / 12,800` bit diffs).
3. **Tier 3 (`lite-mcu`, `T3-MCU-64`):** A dictionary-free `FNV-1a` signed n-gram hasher (`2×` word/bigram polarity boost) and QAT INT8 Residual TinyMLP (`64 -> 192 -> 64`) with integer-only `isqrt_u64` L2 normalization compiles to **`7.57 KB`** of pure static C11 code (`537.06 KB` Flash `.rodata`, **`1,400 B` static SRAM `arena_buf`**, zero `malloc`, zero FPU), achieving **`Max Abs Diff == 0`** bit-exact parity across 100 adversarial probes under GCC 16 and Clang `ASan`/`UBSan`, **`8.17 µs`** host latency, and **`80.50%` `IOT-INTENT` Recall@5** (`6/6` cross-lingual routing in an ESP-IDF demo).

---

## 1. Introduction & Motivation

Standard embedding leaderboards (e.g., MTEB) optimize retrieval scores under abundant GPU VRAM and warm Python processes. In real-world local AI engineering—home automation hubs, offline CLI assistants, personal local RAG daemons, and ESP32 IoT edge nodes—four operational constraints dominate:

1. **Hard Memory Ceilings (No Swap):** A `300M`-parameter FP32 model (`1.21 GB` weights + `~430 MB` Python/PyTorch/activations) is killed (`SIGKILL`, exit `137`) inside a `512 MB` container.
2. **Process Cold-Start:** Unix CLI tools (`cat logs | lite-embed route ...`) spawn per invocation; a `7.9 s` startup makes interactive piping unusable.
3. **Index Footprint:** Storing 50,000 `768d FP32` vectors requires `153.6 MB` of RAM; compressing to `128d INT8` (`6.4 MB`) or `1-bit` (`0.8 MB`) enables sub-millisecond in-RAM search on low-end CPUs.
4. **Silent Numerical Bugs in Compression:** Incorrect attention-mask pooling, missing L2 re-normalization after Matryoshka slicing, FP16 overflow on Turing GPUs, or UTF-8 tokenizer drift between Python and native runtimes never raise exceptions—they silently degrade recall.

To address all four simultaneously, we enforce a strict **Lab vs. Runtime** separation (`lab/` in Python for research/export; `runtime/core-rs/` in Rust and `runtime/mcu-esp32/` in C11 for production) governed by an immutable `model_manifest.json` contract, hard-capped Docker `cgroups` benchmarks, and mandatory 100-probe parity audits.

---

## 2. Evaluation Protocol & Bilingual Benchmark Suite

### 2.1 Suite Composition (`lite-embed-bench-pt-en`, 720 Samples)
All models are evaluated on a SHA256-locked bilingual PT-BR/EN suite (`data/benchmarks/manifest.json`, zero overlap verified against every training and calibration corpus via exact lowercased string exclusion over all `1,025` unique benchmark strings):

- **`IOT-INTENT` (200 queries / 40 intents):** Smart-home commands (PT-BR, EN, and cross-lingual PT↔EN) with high polarity density (*on/off/dim*, *open/close*, *lock/unlock*). Primary metric: `Recall@1`, `Recall@5`, `Top1-Top2 Margin`.
- **`CLI-SCRIPT` (160 queries / 40 commands):** Natural-language Linux/Git/Docker/SQL/systemd intent-to-command retrieval. Primary metric: `NDCG@10`, `Recall@5`.
- **`LOCAL-RAG` (180 queries / 45 passages):** Personal notes, documentation, and technical QA retrieval. Primary metric: `NDCG@10`, `Recall@5`.
- **`STS-CONTROL` (180 pairs: `pt-pt`, `en-en`, `pt-en`):** Semantic similarity sanity guard against representation collapse/anisotropy. Primary metric: `Spearman ρ × 100`.

Composite score is the unweighted mean of `(IOT R@1, CLI NDCG@10, RAG NDCG@10, STS ρ)`. Retention is reported relative to official `BASE-00` (`Composite = 0.938087`, `Mean R@5 = 0.9900`).

### 2.2 Constrained Resource Harness & Parity Protocol
- **Docker `cgroups` Hard Caps:** `--memory=<CAP> --memory-swap=<CAP> --oom-kill-disable=false --network=none --cpus=<N>` with `OMP_NUM_THREADS=1`. Verified via `scripts/oom_selftest.py` (confirms Linux OOM-killer exit `137`).
- **100-Probe Adversarial Parity (`scripts/verify_parity.py`):** Evaluates 100 fixed probes covering empty/whitespace strings, heavy PT-BR diacritics (`"ação, coração, exceção"`), emojis, shell metacharacters, and sequences exceeding `max_seq_length=256`, at both `BS=1` and `BS=8` (exposing padding-mask bugs). Gates: `FP32/Rust >= 0.9999` mean / `>= 0.9995` min; `C11 MCU: Max Abs Diff == 0`.

---

## 3. Tier 1 (`lite-core`): MRL, External-Data `mmap`, PTQ & Rust `core-rs`

### 3.1 Matryoshka Truncation & Vector Compression
Evaluating `BASE-00` with slice + L2 re-normalization yields `512d` (`100.35%`), `256d` (`99.03%`), `128d` (`98.04%`), and `64d` (`92.65%`, rejected against Tier 1's `95%` gate due to `IOT R@1` dropping `91.5% -> 79.5%`). Symmetric per-vector `INT8` (`256 B/vec`, `12×`) incurs `0.00 p.p.` quality loss. Pure `1-bit` Hamming (`32 B/vec`, `96×`) drops to `91.62%`, but **hybrid `1-bit Top-10 -> INT8 rescore`** recovers `+6.84 p.p.` to **`98.46%`**.

### 3.2 External-Data ONNX `mmap` & Quantization Trade-offs
Exporting the full pipeline (`Transformer -> Masked Mean Pooling -> 2_Dense -> 3_Dense -> L2 Norm`) to ONNX opset 18 passed parity (`mean_cos = 1.00000000`, `min_cos = 0.99999994`, `max_abs_diff = 4e-7`). Crucially, monolithic quantized `.onnx` protobuf files duplicated heap buffers during deserialization (`697 MiB` RSS vs `414 MiB` with external data `model.onnx.data` enabling OS `mmap`).

- **INT8 Static QDQ (Rejected):** Gemma 3 activation outliers caused severe parity drift (`mean_cos = 0.9229`, `min_cos = 0.8616`).
- **INT8 Dynamic (`335.2 MiB`):** Fastest Tier 1 (`53.0 ms` p50 in Python ORT, `59.6 ms` in Rust), `98.50%` composite at `256d INT8`, `502.7 MiB` cgroup peak in Python → **`356.1 MiB`** in Rust (`-147 MiB`).
- **INT4 Block-32 (`240.4 MiB`, `MatMulNBits + GatherBlockQuantized`):** Best Tier 1 quality-to-memory trade-off (**`98.59%`** composite, **`99.62%`** R@5, `BS=8` batch consistency `0.99999995`), running in **`356.3 MiB`** in zero-Python Rust `core-rs`.

### 3.3 The 262k Tokenizer Bottleneck
Attempting to run Tier 1 inside `256 MB` RAM triggered OOM (`exit 137`), and profiling `core-rs` exposed why: parsing Gemma 3's `33.5 MB` `262,144`-token `tokenizer.json` consumed **`~105 MiB` heap** and **`1,184–1,576 ms` (`79–82%` of total cold-start)**, whereas loading the ONNX graph took only `229–276 ms`. This empirical bottleneck directly motivated Tier 2.

---

## 4. Tier 2 (`lite-edge`): Vocabulary Pruning & 1M-Pair Distillation

![Tier 2 Distillation Ablation](docs/assets/distillation_ablation.svg)

### 4.1 Systematic Ablations & Negative Results
Applying one variable at a time against `BASE-00` revealed why naive layer-dropping fails and how to break `93.8%` composite retention in `17.2 MiB`:

| Experiment | Student Architecture | Pairs | Disk (`INT4`/`INT8`) | `IOT R@1` (`R@5`) | `CLI NDCG` (`R@5`) | `RAG NDCG` (`R@5`) | `STS` | Composite Ret. (`R@5` Ret.) | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T2-DIST-SVD4-v1` | Gemma 3 4L `[0,7,15,23]` + SVD-256 (CPU) | `12.7k` | — | `31.5%` (`59.5%`) | `37.0%` (`48.1%`) | `41.0%` (`51.7%`) | `60.28` | `45.25%` (`53.6%`) | ❌ Rejected (residual collapse) |
| `T2-A` (L4 GPU) | Gemma 3 4L `[0,7,15,23]` + SVD-384 (`76.6%` E) | `155.7k` | — | `64.0%` (`85.0%`) | `69.5%` (`81.3%`) | `80.2%` (`89.4%`) | `75.16` | `76.98%` (`86.1%`) | ❌ Rejected (depth discontinuity) |
| `T2-B v1` (L4 GPU) | `multilingual-e5-small` **8L** + `16k` Unigram | `155.7k` | — | `78.0%` (`94.5%`) | `78.5%` (`86.9%`) | `90.2%` (`93.9%`) | `84.46` | `88.27%` (`92.7%`) | ⚠️ Near gate (4L cut + random head) |
| `T2-B v2` (L4 GPU) | `multilingual-e5-small` **12L intact** + `8k` + **Procrustes** | `155.8k` | `16.7 MiB` | `80.5%` (`97.0%`) | `84.7%` (`90.0%`) | `93.0%` (`97.2%`) | `85.49` | `91.58%` (`95.7%`) | ✅ Passed all Tier 2 gates |
| **`T2-B v3` (T4 GPU)** | `multilingual-e5-small` **12L intact** + **`10.2k`** + **Procrustes** | **`1.00M`** | **`17.2 MiB`** | **`82.5%` (`98.0%`)** | **`89.7%` (`94.4%`)** | **`94.0%` (`98.9%`)** | **`85.83`** | **`93.82%` (`98.1%`)** | ⭐ **Production Winner** |

**Key Mechanisms Driving `T2-B v3` (`93.82%` Composite / `98.07%` Mean R@5):**
1. **Intact 12-Layer Depth + Unigram Pruning (`250k -> 10,240`):** Pruning the 100-language vocabulary down to PT-BR, EN, and CLI syntax shrank `tokenizer.json` to **`0.63 MiB`** (`11.0 ms` Rust load, **`143×` faster** than Gemma 262k) while keeping all 12 pretrained Transformer layers intact (`25.6M` params).
2. **Closed-Form Ridge Procrustes Head Init:** Solving `W = (E_s^T E_s + λI)^{-1} E_s^T E_t` on 12,000 cached Teacher embeddings initialized the `384 -> 128` projection head at `cos0 = 0.7782` on Epoch 0, preventing early gradient shock to pretrained layers.
3. **Paired KL-Ranking + MRL Supervision at 1M Scale:** Combining temperature-scaled in-batch `KL-Ranking (τ=0.05)`, direct `Cosine`, `Relational MSE` against `256d` Teacher similarity matrices, and `64d` MRL prefix loss over `1,000,000` diverse pairs (`Tatoeba`, `TED Talks`, `WikiMatrix`, `OpenSubtitles`, `All-NLI triplets`, `StackExchange Tech`, `CodeSearchNet`, `Natural Questions`, `Wikipedia PT/EN`, plus combinatorial polarity IoT/CLI pairs) pushed every domain above `90%` retention.
4. **Hardware Precision Discovery on Turing (`sm_75`):** Benchmarking on Tesla T4 exposed two real-world ML systems pitfalls: (a) PyTorch 2.x reports `is_bf16_supported() == True` via slow software emulation (`154 texts/s` vs `644 texts/s` in FP32), and (b) Gemma 3 silently overflows to `NaN` in FP16 on Turing. Gating BF16 strictly on `compute_capability >= 8.0`, running Teacher in FP32 `memmap` (`200 texts/s` sustained over 2M passages) and Student in native FP16 Tensor Cores + `sdpa` solved both cleanly (`11.19` Colab Compute Units total).
5. **Drop-In Rust Execution in `64 MB` RAM:** Plugging `T2-RS-I4-128-V3` directly into `core-rs` with **zero runtime code changes** passed 100-probe parity (`mean_cos = 1.00000000`, `min_cos = 0.99999995`, `i8_max_abs_diff = 0`, `0 / 12,800` bit diffs) and ran stably in **`64 MB` hard-cap zero-swap Docker** at **`34.71 MiB` cgroup peak**, `83.2 ms` cold-start (`1 vCPU`), and `15.7 ms` p50 (`8.1 ms` in INT8). Even its **`64d` MRL slice (`64 B/vec`, `48×` smaller)** retains `95.66%` Mean R@5.

---

## 5. Tier 3 (`lite-mcu`): Zero-Malloc, Zero-FPU Static C11 for ESP32

For microcontrollers without an OS, dynamic heap, or FPU (`ESP32`, `ESP32-S3`, `ESP32-C3`), Transformers and token dictionaries are infeasible. We design a **100% integer-only** pipeline:

1. **Dictionary-Free `FNV-1a` Signed N-gram Hashing:** Deterministic UTF-8 PT-BR diacritic folding (`0xC3` Latin-1 table) + `FNV-1a 32-bit` hashing of char 3-grams, char 4-grams, word unigrams (`2×` weight), and adjacent word bigrams (`2×` weight) into `8,192` signed buckets. Our ablation (`v1 -> v2`) proved that boosting word/bigram weights `2×` and adding `40` in-batch polarity contrastive batches per epoch against `128d` Teacher KL-Ranking increased `IOT-INTENT` Recall@1 by **`+10.5 p.p.` (`44.0% -> 54.5%`)** and Recall@5 by **`+10.0 p.p.` (`70.5% -> 80.5%`)**.
2. **QAT INT8 Residual TinyMLP & Integer `isqrt_u64` L2 Norm:** `Sparse BoW (8192×64 INT8)` → `Integer L2 Norm` → `FC1 (64→192, ReLU, fixed-point requant)` → `FC2 (192→64) + fixed-point residual skip` → `Integer L2 Norm` → `int8_t[64]` (`64 B`) and bitpacked `uint32_t[2]` (`8 B`).
3. **Static C11 Verification (`runtime/mcu-esp32/`):**
   - **Code & Memory:** `7.57 KB` `.text` (`0 B` `.data`/`.bss`), `537.06 KB` Flash `.rodata`, **`1,400 B` (`1.37 KB`) static SRAM `arena_buf`** (`250×` below the `< 350 KB` budget).
   - **Zero Heap / Zero FPU Audit:** `nm -u lite_mcu.o lite_mcu_tok.o` confirms only `memset` (zero `malloc`, `free`, or `libm`).
   - **Bit-Exact Parity:** Compiled under GCC 16 and Clang with `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -fsanitize=address,undefined`, passing all 100 adversarial probes with **`Max Abs Diff == 0`** and **`0` bit mismatches** at **`8.17 µs`** host latency (`-O3`), routing `6/6` cross-lingual PT-BR→EN intents in `examples/esp32_iot_router/`.

---

## 6. Pareto Frontier & External Public MTEB v2 Validation

![Pareto Frontier](docs/assets/pareto_ram_quality.svg)

Spanning `BASE-00` to `T3-MCU-64`, `lite-embedding-agent` delivers **4 orders of magnitude in RAM reduction (`1,640 MiB -> 1.4 KB`)**, **`2,308×` disk/Flash reduction**, and **`15,696×` host latency reduction**, with **`T2-RS-I4-128-V3`** standing out as the universal edge sweet spot (`17.2 MiB`, `34.7 MiB` RAM, `93.82%` composite, `98.07%` Mean R@5).

### 6.1. Zero-Contamination Public MTEB v2 / BEIR / MASSIVE Benchmark

To rule out overfitting to our curated 720-sample suite, we evaluated all published artifacts against **9 external market baselines** on **12 official MTEB v2 tasks (`14` subsets: `Assin2STS`, `Assin2RTE`, `SICK-BR-STS`, `MassiveIntentClassification` PT & EN, `BelebeleRetrieval` PT & cross-lingual PT↔EN, `MultilingualNanoMSMARCORetrieval` PT, `SciFact`, `NFCorpus`, `ArguAna`, `STSBenchmark`, `Banking77Classification`)**, excluding `Tatoeba` to guarantee strict zero contamination, with official per-model prompts and unified single-thread local CPU profiling (`mteb==2.28.16`, `configs/public_mteb_benchmark.yaml`):

![Public MTEB v2 Pareto Frontier](docs/assets/mteb_public_pareto.svg)

| Model | Disk (MiB) | Peak RSS (`1T`) | Cold-Start (`1T`) | PT Avg (6) | XL PT↔EN (2) | EN BEIR (3) | Short-7 Avg | **Overall (14)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` | `1,210.8` | `1,226.6 MiB` | `8,095 ms` | `78.65` | `95.58` | `60.67` | `82.72` | `78.86` |
| **`lite-embed-core-v1 (INT4 256d)`** | **`240.4`** | **`356.3 MiB`** *(Rust)* | `1,665 ms` | **`77.25`** | **`92.97`** | **`58.29`** | **`82.01`** | **`77.27`** (`98.0%`) |
| `Qwen/Qwen3-Embedding-0.6B` *(Teacher)* | `~1,200` | — | — | `74.76` | `93.74` | `57.15` | `75.94` | `74.62` |
| `BAAI/bge-m3` *(Teacher)* | `~2,270` | — | — | `76.43` | `92.41` | `49.50` | `77.93` | `73.56` |
| **`lite-embed-edge-v2 (GGUF Q4_K_M 384d)`** ⭐ | **`22.2`** | **`64.9 MiB`** *(llama)* | **`146.5 ms`** | **`71.70`** | **`87.27`** | **`46.09`** | **`72.80`** | **`68.97`** |
| `intfloat/multilingual-e5-small` | `470.0` | `981.4 MiB` | `8,260 ms` | `72.06` | `87.17` | `45.96` | `72.31` | `68.78` |
| **`lite-embed-edge-v2 (ONNX INT4 384d)`** ⭐ | **`18.6`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | **`71.54`** | **`86.70`** | **`45.79`** | **`72.41`** | **`68.69`** |
| **`lite-embed-edge-v2 (ONNX INT4 256d MRL)`** | **`18.6`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | `71.55` | `86.55` | `45.79` | `72.39` | **`68.65`** |
| **`lite-embed-edge-v2 (ONNX INT8 384d)`** | `28.6` | **`49.3 MiB`** *(Rust)* | **`93.6 ms`** | `71.44` | `86.53` | `45.42` | `72.62` | **`68.49`** |
| **`lite-embed-edge-v2 (ONNX INT4 128d MRL)`** | **`18.6`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | `71.06` | `84.47` | `44.29` | `72.00` | **`67.67`** |
| `ibm-granite/granite-embedding-107m-multilingual` | `217.6` | `946.5 MiB` | `7,685 ms` | `67.96` | `88.68` | `47.01` | `69.02` | `67.26` |
| **`lite-embed-edge-v1 (INT4 128d)`** | `17.2` | `34.7 MiB` *(Rust)* | `83.2 ms` | `69.37` | `80.07` | `36.72` | `72.80` | `64.55` |
| **`lite-embed-edge-v2 (ONNX INT4 64d MRL)`** | **`18.6`** | **`40.0 MiB`** *(Rust)* | **`94.1 ms`** | `69.27` | `77.98` | `37.92` | `70.29` | **`63.91`** |
| **`lite-embed-edge-v1 (INT8 128d)`** | `26.2` | `45.6 MiB` *(Rust)* | `84.6 ms` | `68.72` | `79.42` | `35.44` | `72.50` | `63.86` |
| `paraphrase-multilingual-MiniLM-L12-v2` | `476.4` | `917.4 MiB` | `7,037 ms` | `66.77` | `80.84` | `29.01` | `72.90` | `62.27` |
| **`lite-embed-edge-v1 (INT4 64d MRL)`** | `17.2` | `34.7 MiB` *(Rust)* | `83.2 ms` | `66.58` | `69.68` | `29.69` | `70.32` | `59.65` |
| `BAAI/bge-small-en-v1.5 (EN)` | `128.2` | `682.7 MiB` | `5,874 ms` | `54.57` | `51.22` | `54.87` | `65.78` | `59.49` |
| `static-similarity-mrl-multilingual-v1` | `416.1` | `952.9 MiB` | `4,911 ms` | `58.52` | `70.83` | `38.82` | `65.57` | `58.71` |
| `all-MiniLM-L6-v2 (EN)` | `87.4` | `627.1 MiB` | `6,025 ms` | `50.27` | `43.77` | `48.80` | `64.06` | `54.61` |
| `minishlab/potion-multilingual-128M` | `512.5` | `2,438.1 MiB` | `6,369 ms` | `53.90` | `64.30` | `34.20` | `60.76` | `53.84` |
| `snowflake-arctic-embed-xs (EN)` | `87.0` | `606.1 MiB` | `5,957 ms` | `50.08` | `46.84` | `49.42` | `58.60` | `53.09` |
| **`lite-embed-mcu-v1 (C11 INT8 64d)`** | **`0.52`** | **`0.0014 MiB`** *(SRAM)* | **`< 0.01 ms`** | — | — | — | **`49.22`** | *(MCU Short-7)* |

**Key External Findings & Empirical `edge-v1 -> edge-v2` Validation (`v0.3.0`):**
1. **`lite-embed-core-v1` (`240.4 MiB`)** retains **`97.98%`** of full `embeddinggemma-300m` (`77.27` vs `78.86`) while outperforming `multilingual-e5-small` (`+8.49`) at half the disk size and `granite-107m-multilingual` (`+10.01`).
2. **Hypothesis-Driven `edge-v2` (Apache-2.0, Adaptive Multi-Teacher + WiSE-FT + Block-32 QAT INT4 + Native GGUF):** Combining `BAAI/bge-m3` (MIT) + `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0) with empirically calibrated adaptive domain weights, Cross-Encoder hard-negative mining (`BAAI/bge-reranker-v2-m3`) merged via **WiSE-FT (`0.80A + 0.20B`, FP32 `69.38`)**, and zero-drift **Multi-Scale Block-32 INT4 QAT** on a pure `384d` `XLMRobertaModel` with dual-synced `16,384` Unigram (`tokenizer.json` + `sentencepiece.bpe.model`):
   - **Full 4-Quantization GGUF & MRL Suite (`llama-server b13733`):** `F16` (`54.1 MiB`) = **`69.04`** (`128d: 67.91`), `Q8_0` (`29.5 MiB`) = **`69.01`** (`256d: 68.86`, `128d: 67.90`, `64d: 64.18`), **`Q4_K_M` (`22.2 MiB`) = `68.97`** (`256d: 68.85`, **`128d: 68.05`**, `64d: 64.13` — outperforming full `470 MiB` `intfloat/multilingual-e5-small` `68.78` at both `384d` and `256d`!), and **`Q4_0` (`19.4 MiB`, pure Block-32 QAT match) = `68.74`** (`128d: 67.64`, `NanoMSMARCO_pt: 55.48`, `95.22%` internal retention, `18.7 ms` `1T` p50) — confirming that Block-32 INT4 QAT preserves ranking accuracy (`-0.30` vs `F16`) even when raw vector cosine drops to `0.9773`.
   - **`lite-embed-edge-v2` ONNX INT4 (`18.6 MiB`, `40.0 MiB` RAM)** scores **`68.69` (`384d`) / `68.65` (`256d`) / `67.67` (`128d`, beating `218 MiB` `granite-107m`!) / `63.91` (`64d`, beating `476 MiB` `paraphrase-mMiniLM`!)**, lifting `NanoMSMARCO_pt` by **`+13.38` (`41.50 -> 54.88`)** and `SciFact` by **`+14.41` (`46.92 -> 61.33`)** over `edge-v1`, with **`1.00000000` (`0/38,400` bit diffs)** Python-to-Rust parity.
3. **Ecosystem & Zero-PyTorch Runtime (`v0.2`–`v0.3`):** `core-rs` now ships built-in Hugging Face Hub pulling (`lite-embed pull edge-int4 --with-ort` with SHA-256 verification), an OpenAI-compatible HTTP server (`lite-embed serve`, `41.7 MiB` RAM in `64 MB` Docker), a native PyO3 `abi3-py39` Python SDK (`lite-embed`, zero Python deps, `75.9 MiB` RSS, `12.7 ms` p50), and dedicated GGUF weights (`arthurhdr/lite-embed-edge-v2-GGUF`) for Ollama and `llama.cpp`.

---

## 7. Limitations & Future Work (`v0.4` → `v1.0`)

1. **Physical Edge Hardware Telemetry:** All Tier 1–2 constrained numbers were measured via strict zero-swap Linux `cgroups` containers on x86_64, and Tier 3 latency on host x86_64 (`8.17 µs`). Direct measurements on physical Raspberry Pi Zero 2 W / RPi 5 and ESP32-S3 (`esp_timer` + mW power draw) are planned next.
2. **Global In-Batch Negatives in Hard-Negative Stage 2:** Our Stage 2 ablation revealed that pure local `1+7` `Listwise KL + MarginMSE` without global in-batch InfoNCE causes narrow-cone anisotropy on out-of-domain BEIR (`Checkpoint B` alone dropped to `20.03` BEIR-3 before WiSE-FT `0.80A+0.20B` restored and surpassed Stage 1 at `47.01`). Future Stage 2 runs will jointly include global in-batch contrastive denominators.
3. **Tier 3 Polarity Ceiling:** A dictionary-free bag-of-n-grams MLP achieves `80.5%` `IOT R@5`, `49.22` public MTEB `Short-7`, and `6/6` on focused smart-home routing tables, but lags attention models on 40-way fine-grained R@1 (`54.5%`). Exploring compact 1D depthwise-separable convolutions (INT8) in `< 16 KB` SRAM is an active direction.
4. **Hybrid Persistent Index (`sqlite-vec` + FTS5):** Integrating persistent disk-backed hybrid BM25 + INT8/1-bit vector search directly into `lite-embed`.
