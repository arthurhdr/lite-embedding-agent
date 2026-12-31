# BENCHMARK.md — Protocolo Científico de Avaliação e Resultados

## 1. Filosofia de Benchmark
Neste projeto, **"parece rápido"** ou **"testei três frases e funcionou"** não são aceitos como evidência. Toda alteração nos pesos, no tokenizador ou no runtime é julgada exclusivamente pelas métricas registradas sob o protocolo abaixo.

---

## 2. Ambientes Padronizados de Teste (Hardware Profiles)

Para garantir comparabilidade mesmo desenvolvendo em uma máquina principal mais forte, os benchmarks de performance devem declarar explicitamente em qual perfil rodaram:

| Profile ID | Descrição | Limite de CPU | Limite de RAM | Como Executar / Simular |
| :--- | :--- | :--- | :--- | :--- |
| **`PROF-DEV`** | Máquina local nativa (referência rápida) | Sem limite artificial (`1 thread` e `N threads` medidos separados) | Nativo | Execução direta para sanity check |
| **`PROF-T1-CONSTRAINED`** | Simulação de PC Low-End / RPi 4 | `1.0 vCPU` (1 thread de inferência) | `512 MB` (hard limit sem swap) | Docker cgroups (`scripts/run_constrained_bench.sh --tier 1`) |
| **`PROF-T2-EDGE`** | Simulação de RPi Zero 2W / Gateway IoT | `0.5 vCPU` (1 thread) | `128 MB` (hard limit sem swap) | Docker cgroups (`scripts/run_constrained_bench.sh --tier 2`) |
| **`PROF-T3-MCU`** | ESP32 / ESP32-S3 (Real ou QEMU/Renode + Análise Estática ELF) | `240 MHz` Xtensa LX6/LX7 | `512 KB SRAM` (+ `4MB PSRAM` opcional) | `idf.py size-components` + ciclos de clock (`esp_timer_get_time`) |

---

## 3. Suíte de Datasets de Avaliação (`data/benchmarks/`)

A suíte é dividida em 4 domínios alinhados ao `CONTEXT.md`, sempre avaliando **PT-BR** e **EN** (incluindo *cross-lingual* quando uma query em PT-BR busca um comando/doc em EN):

1. **`IOT-INTENT-500` (500 queries / 80 intenções canônicas):**
   * *Objetivo:* Avaliar roteamento autônomo de dispositivos inteligentes e comandos de voz/texto curtos com variações coloquiais, erros leves de digitação e sinônimos.
   * *Métrica Principal:* `Recall@1` e `Recall@3` + Margem de Confiança (*Top-1 vs Top-2 gap* para rejeitar falsos positivos).
2. **`CLI-SCRIPT-400` (400 problemas naturais -> scripts, flags CLI e linhas de log):**
   * *Objetivo:* Avaliar scripting *on-the-fly* e filtragem semântica em terminal.
   * *Métrica Principal:* `Recall@5` e `NDCG@10`.
3. **`LOCAL-RAG-600` (600 pares pergunta -> parágrafo de nota pessoal / documentação técnica):**
   * *Objetivo:* Avaliar assistente pessoal local em PCs modestos (`seq_len` até `256` tokens).
   * *Métrica Principal:* `NDCG@10` e `Recall@5`.
4. **`STS-CONTROL-500` (500 pares graduados de 0 a 5 em similaridade semântica):**
   * *Objetivo:* Detectar colapso geométrico (anisotropia) do espaço vetorial após quantizações agressivas ou poda.
   * *Métrica Principal:* `Spearman` ($\rho \times 100$).

---

## 4. Regras Rígidas de Medição

1. **Aquecimento (*Warm-up*):** Descartar as primeiras `10` inferências ao medir `Warm Latency`, mas medir separadamente a execução do zero absoluto do processo SO para registrar `Cold-Start Latency`.
2. **Tamanho de Lote Realista (`batch_size = 1`):** Dispositivos de borda e CLIs processam eventos unitários em tempo real. Medir throughput apenas com `batch_size = 64` mascara a latência real percebida pelo usuário. Ambos (`BS=1` latência e `BS=32` indexação em lote) podem ser reportados, mas **`BS=1` é obrigatório**.
3. **Medição Externa de Memória:** Nunca confiar apenas em `torch.cuda` ou contadores internos de tensores. O **`Peak RSS`** deve ser medido no nível do Sistema Operacional (incluindo o binário, runtime, alocador, tokenizador e grafo carregado).
4. **Orçamentos de Qualidade (*Quality Gates*):**
   * **Tier 1 (`lite-core`):** Retenção mínima exigida de **$\ge 95\%$** da pontuação composta do Baseline.
   * **Tier 2 (`lite-edge`):** Retenção mínima exigida de **$\ge 90\%$** nos domínios `IOT-INTENT` e `CLI-SCRIPT`, e **$\ge 85\%$** em `LOCAL-RAG`.
   * **Tier 3 (`lite-mcu`):** Retenção mínima exigida de **$\ge 88\%$** especificamente em `IOT-INTENT-500` (foco de produto do microcontrolador).

---

## 5. Tabelas Mestre de Resultados (Registro Vivo)

> **Instrução para o Agente:** Sempre que um experimento oficial for concluído, adicione uma nova linha documentada abaixo sem apagar o histórico anterior, referenciando o arquivo de configuração (`configs/*.yaml`) e o hash do commit.

### 5.1. Matriz Principal — Memória × Velocidade × Qualidade (`1 Thread`, `BS=1`)

> **Nota sobre Perfil de Execução do `BASE-00`:** `google/embeddinggemma-300m` em `FP32` (PyTorch CPU) consome `1163.1 MiB` de Peak RSS em inferência isolada (`1639.5 MiB` na suíte completa), excedendo o teto rígido de `512 MB` do `PROF-T1-CONSTRAINED`. Portanto, o `BASE-00` foi medido em `PROF-DEV` (1 thread, `BS=1`, AMD Ryzen 5 PRO 4650U, `configs/baseline_gemma.yaml`, suíte v1 de `720` amostras, `seed=42`, relatório `artifacts/baseline_gemma_20261223T175740Z.json`). Os experimentos otimizados das Fases 2–4 rodarão dentro do `PROF-T1-CONSTRAINED` / `PROF-T2-EDGE`.

| ID Experimento | Tier | Técnica / Formato | Dim (`d`) | Disco (MB) | Peak RSS (MB) | Cold Start (ms) | Latência p50 / p95 (ms) | Bytes / Vetor | IOT `R@1` | CLI `NDCG@10` | RAG `NDCG@10` | STS ($\rho$) | Retenção Média (%) | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE-00` | Base | EmbeddingGemma FP32 (PyTorch, `PROF-DEV` 1T) | `768` | `1210.8` | `1163.1` *(1639.5 eval)* | `7911.4` | `128.3 / 157.2` | `3072 B` | `91.50%` | `96.28%` | `98.66%` | `88.79` | `100.0%` | ✅ Medido (Fase 1) |
| `T1-MRL-512` | T1 | FP32 + MRL Slice + L2 (PyTorch) | `512` | `1210.8` | `1163.1` | `7911.4` | `128.3 / 157.2` | `2048 B` | `92.50%` | `96.45%` | `98.49%` | `89.09` | `100.35%` | ✅ Medido (Fase 2.1) |
| `T1-MRL-256` | T1 | FP32 + MRL Slice + L2 (PyTorch) | `256` | `1210.8` | `1163.1` | `7911.4` | `128.3 / 157.2` | `1024 B` | `88.50%` | `95.93%` | `98.42%` | `88.74` | `99.03%` | ✅ Medido (Fase 2.1) |
| `T1-MRL-128` | T1 | FP32 + MRL Slice + L2 (PyTorch) | `128` | `1210.8` | `1163.1` | `7911.4` | `128.3 / 157.2` | `512 B` | `87.00%` | `93.92%` | `97.76%` | `89.22` | `98.04%` | ✅ Medido (Fase 2.1) |
| `T1-MRL-64` | T1 | FP32 + MRL Slice + L2 (PyTorch) | `64` | `1210.8` | `1163.1` | `7911.4` | `128.3 / 157.2` | `256 B` | `79.50%` | `89.48%` | `93.39%` | `85.29` | `92.65%` | ⚠️ Abaixo Gate 95% (Fase 2.1) |
| `T1-ONNX-FP32` | T1 | ONNX FP32 Full Pipeline (`ORT 1.32`, `PROF-DEV` 1T) | `768` | `1215.2` | `581.7` *(OOM em 512m)* | `2103.5` | `81.4 / 105.6` | `3072 B` | `91.50%` | `96.28%` | `98.66%` | `88.79` | `100.00%` | ✅ Medido (Fase 2.2) |
| `T1-ONNX-I8-STAT` | T1 | ONNX INT8 Static QDQ (`MatMul+Gather`, `PROF-DEV` 1T) | `768` | `349.2` | *`>500`* | `2331.7` | `64.0 / 87.0` | `3072 B` | `89.50%` | `95.17%` | `97.28%` | `87.67` | `98.51%` | ⚠️ Inferior a I8-DYN (Fase 2.3) |
| `T1-ONNX-I8-DYN` | T1 | ONNX INT8 Dynamic (`MatMul+Gather`, **`PROF-T1-CONSTRAINED`**) | `768` | `335.2` | `502.7` *(cgroup)* | `1548.1` | **`53.0 / 75.0`** | `3072 B` | `90.50%` | `95.40%` | `98.38%` | `89.03` | `99.49%` | ✅ Medido em 512MB (Fase 2.3) |
| `T1-ONNX-I8-256` | T1 | ONNX INT8 Dyn + MRL 256 + Vetor INT8 (**`PROF-T1-CONSTRAINED`**) | `256` | `335.2` | `502.7` *(cgroup)* | `1548.1` | **`53.0 / 75.0`** | **`256 B`** (`12×`) | `87.50%` | `95.24%` | `98.01%` | `88.87` | **`98.50%`** | ✅ **Candidato Velocidade** (Fase 2.4) |
| `T1-ONNX-I4` | T1 | ONNX INT4 b32 (`MatMulNBits+Gather`, **`PROF-T1-CONSTRAINED`**) | `768` | **`240.4`** | **`466.6`** *(cgroup)* | `1534.8` | `102.0 / 129.3` | `3072 B` | `90.50%` | `95.45%` | `98.28%` | `89.10` | `99.49%` | ✅ Medido em 512MB (Fase 2.3) |
| `T1-ONNX-I4-256` | T1 | ONNX INT4 b32 + MRL 256 + Vetor INT8 (**`PROF-T1-CONSTRAINED`**) | `256` | **`240.4`** | **`466.6`** *(cgroup)* | `1534.8` | `102.0 / 129.3` | **`256 B`** (`12×`) | `88.00%` | `95.07%` | `97.89%` | `88.99` | **`98.59%`** | ✅ **Candidato Memória** (Fase 2.4) |
| `T1-ONNX-I4-128` | T1 | ONNX INT4 b32 + MRL 128 + Vetor INT8 (**`PROF-T1-CONSTRAINED`**) | `128` | **`240.4`** | **`466.6`** *(cgroup)* | `1534.8` | `102.0 / 129.3` | **`128 B`** (`24×`) | `86.00%` | `93.97%` | `97.31%` | `89.25` | **`97.68%`** | ✅ Compacto 24× (Fase 2.4) |
| `T1-BIN-256` | T1 | ONNX INT8 Dyn + Binary 1-bit Puro (`PROF-T1-CONSTRAINED`) | `256` | `335.2` | `502.7` *(cgroup)* | `1548.1` | `53.0 / 75.0` | **`32 B`** (`96×`) | `77.00%` | `89.55%` | `93.12%` | `84.12` | `91.62%` | ⚠️ Requer Re-rank (Fase 2.4) |
| `T1-HYB-256` | T1 | ONNX INT8 Dyn + **Híbrido `1-bit Top-10 → INT8`** (`PROF-T1-CONSTRAINED`, Python ORT) | `256` | `335.2` | `502.7` *(cgroup)* | `1548.1` | `53.0 / 75.0` | `32 B` RAM + `256 B` | `88.00%` | `94.94%` | `97.66%` | `88.87` | **`98.46%`** | ✅ Melhor Índice (Fase 2.4) |
| `T1-RS-I8-256` | T1 | **`core-rs` (Rust Zero-Python)** + ONNX INT8 Dyn + 256d INT8/Híbrido (`512 MB`) | `256` | `335.2` | **`356.1`** *(cgroup, `-147 MB` vs Py)* | `1927.0` *(tok `1576` + ort `276`)* | **`59.6 / 88.7`** | `256 B` / `32 B` | `87.50%` | `95.24%` | `98.01%` | `88.87` | **`98.50%`** | ✅ **Runtime Rust T1** (Fase 3) |
| `T1-RS-I4-256` | T1 | **`core-rs` (Rust Zero-Python)** + ONNX INT4 b32 + 256d INT8 (`512 MB`) | `256` | **`240.4`** | **`356.3`** *(cgroup, `-110 MB` vs Py)* | `1496.6` *(tok `1184` + ort `229`)* | `90.9 / 120.1` | **`256 B`** (`12×`) | `88.00%` | `95.07%` | `97.89%` | `88.99` | **`98.59%`** | ✅ **Runtime Rust T1** (Fase 3) |
| `T2-RS-I4-128` | T2 | `core-rs` (Rust) + Student v2 (`155k` pares, 12L `8k`, INT4 b32, `64 MB`) | `128` | `16.7` | `33.2` *(cgroup em `64 MB`)* | `82.0` *(118.8 em 0.5v)* | `15.1 / 19.4` *(17.3 em 0.5v)* | `128 B` (`24×`) | `80.50%` *(`R@5 97.0%`)* | `84.66%` *(`R@5 90.0%`)* | `92.99%` *(`R@5 97.2%`)* | `85.49` | `91.58%` *(`R@5 95.7%`)* | ✅ Baseline T2 v2 (Fase 4) |
| `T2-RS-I8-128` | T2 | `core-rs` (Rust) + Student v2 (`155k` pares, 12L `8k`, INT8 Dyn, `64 MB`) | `128` | `25.4` | `44.6` *(cgroup em `64 MB`)* | `82.2` *(140.5 em 0.5v)* | `9.1 / 12.2` *(9.3 em 0.5v)* | `128 B` (`24×`) | `81.00%` *(`R@5 97.0%`)* | `85.85%` *(`R@5 89.4%`)* | `90.32%` *(`R@5 96.7%`)* | `85.25` | `91.26%` *(`R@5 95.3%`)* | ✅ Variante v2 (Fase 4) |
| `T2-RS-I4-128-V3` | T2 | **`core-rs` (Rust Zero-Python)** + Student **v3 (`1M` pares**, 12L `10k`, INT4 b32 + `128d` INT8, **`64 MB`**) | `128` | **`17.2`** *(`70.4×`)* | **`34.7`** *(cgroup em `64 MB`!)* | **`83.2`** *(115.5 em 0.5v)* | **`15.7 / 20.9`** *(16.9 em 0.5v)* | **`128 B`** (`24×`) | **`82.50%`** *(`R@5 98.0%`)* | **`89.70%`** *(`R@5 94.4%`)* | **`94.01%`** *(`R@5 98.9%`)* | **`85.83`** | **`93.82%`** *(`R@5 98.1%`)* | ✅ **Vencedor Tier 2 v3** (Fase 4) |
| `T2-RS-I4-64-V3` | T2 | **`core-rs` (Rust Zero-Python)** + Student **v3 (`1M` pares)** + MRL **`64d` INT8** (`64 MB`) | `64` | **`17.2`** | **`34.7`** *(cgroup em `64 MB`!)* | **`83.2`** | **`15.7 / 20.9`** | **`64 B`** (`48×`) | `75.00%` *(`R@5 95.5%`)* | `84.63%` *(`R@5 92.5%`)* | `90.05%` *(`R@5 96.1%`)* | `82.65` | `88.56%` *(`R@5 95.7%`)* | ✅ **Ultra-Compacto `64 B`** (Fase 4) |
| `T2-RS-I8-128-V3` | T2 | **`core-rs` (Rust Zero-Python)** + Student **v3 (`1M` pares**, 12L `10k`, INT8 Dyn, `64 MB`) | `128` | `26.2` | **`45.6`** *(cgroup em `64 MB`!)* | **`84.6`** *(126.3 em 0.5v)* | **`8.1 / 12.1`** *(8.3 em 0.5v)* | `128 B` (`24×`) | `82.50%` *(`R@5 97.5%`)* | `88.14%` *(`R@5 94.4%`)* | `92.88%` *(`R@5 98.3%`)* | `85.43` | `92.99%` *(`R@5 97.7%`)* | ✅ **Sub-9ms Speed v3** (Fase 4) |
| **`T2-RS-I4-256-V4`** | T2 | **`core-rs` (Rust Zero-Python)** + **`edge-v2` (100% MIT, `bge-m3` PCA-256, `1.12M` pares, `16.4k` vocab, INT4 b32, `64 MB`)** | **`256`** | **`19.0`** *(`63.8×`)* | **`38.4`** *(cgroup em `64 MB`!)* | **`91.7`** *(120 em 0.5v)* | **`14.8 / 20.6`** *(0.5v `p50`)* | **`256 B`** (`12×`) | **`82.50%`** *(`R@5 96.5%`)* | **`89.75%`** *(`R@5 95.6%`)* | **`95.92%`** *(`R@5 99.4%`)* | **`87.74`** | **`94.85%`** *(vs Gemma!)* | ⭐ **Vencedor MIT `v0.3.0`** |
| **`T2-RS-I8-256-V4`** | T2 | **`core-rs` (Rust Zero-Python)** + **`edge-v2` (100% MIT, `16.4k` vocab, INT8 Dyn, `64 MB`)** | **`256`** | `28.7` | **`49.7`** *(cgroup em `64 MB`!)* | **`96.5`** | **`8.2 / 9.3`** *(0.5v `p50`)* | **`256 B`** (`12×`) | `82.50%` | `89.75%` | `95.92%` | `87.74` | **`~94.8%`** | ✅ **Sub-9ms MIT `v0.3.0`** |
| `T3-MCU-64` | T3 | **`mcu-esp32` (C11 Estático, Zero `malloc`/FPU)** + FNV-1a Hash + QAT INT8 TinyMLP | `64` | **`0.52`** *(`537 KB` Flash, `2308×`)* | **`0.0014`** *(`1.4 KB` SRAM!)* | **`<0.01`** *(init estático)* | **`0.008`** *(host `-O3`; `<0.3` est. ESP32)* | **`64 B / 8 B`** (`48× / 384×`) | `54.50%` *(`R@5 80.5%`)* | `44.35%` *(N/A alvo)* | `41.16%` *(N/A alvo)* | `46.63` *(`pt-en 69.3`)* | `80.90%` *(`IOT R@5`)* | ✅ **Runtime MCU C11** (Fase 5) |

#### Detalhamento Complementar do Baseline Oficial (`BASE-00` — Suíte v1, 720 amostras)
* **Configuração & Ambiente:** `configs/baseline_gemma.yaml` | `google/embeddinggemma-300m` (`FP32`, `max_seq_length=256`, `seed=42`) | Python `3.12.16`, `torch 2.16.0+cpu`, `transformers 5.27.1`, `sentence-transformers 6.3.0` | Dataset manifest `v1.0.0` (`200` IOT + `160` CLI + `180` RAG + `180` STS).
* **Latência `PROF-DEV` Multi-Thread (`12 threads`):** `BS=1` -> `p50 = 85.8 ms`, `p95 = 130.0 ms` (`10.8 texts/s`) | `BS=32` -> `33.1 texts/s`.
* **Qualidade Detalhada (`Composite Score = 0.9381`):**
  * `IOT-INTENT` (`200q / 40c`): `R@1 = 91.50%`, `R@3 = 99.50%`, `R@5 = 99.50%`, `NDCG@10 = 96.57%`, `Top1-Top2 Margin = 0.1376`, Cross-lingual `R@1 = 89.17%`.
  * `CLI-SCRIPT` (`160q / 40c`): `R@1 = 92.50%`, `R@5 = 97.50%`, `NDCG@10 = 96.28%`, `Top1-Top2 Margin = 0.1659`, Cross-lingual `NDCG@10 = 96.35%`.
  * `LOCAL-RAG` (`180q / 45c`): `R@1 = 96.67%`, `R@5 = 100.00%`, `NDCG@10 = 98.66%`, `Top1-Top2 Margin = 0.2364`, Cross-lingual `NDCG@10 = 97.95%`.
  * `STS-CONTROL` (`180 pairs`): `Spearman = 88.79` (`pt-pt = 87.55`, `en-en = 86.68`, `pt-en = 93.20`).

#### Detalhamento Fase 2 (`configs/tier1_mrl_int8.yaml` — Etapas 2.1 a 2.4)
* **Curva MRL (`artifacts/tier1_mrl_fp32_20261223T183912Z.json`):** `Recall@5` médio retido em `100.21%` (`512d`), `99.62%` (`256d`), `99.27%` (`128d`) e `98.51%` (`64d`). No `Composite Score` e em `IOT R@1`, `64d` cai para `92.65%` (`IOT R@1 = 79.50%`), abaixo do gate de `95%`. **`256d` (`99.03%`) e `128d` (`98.04%`)** são os pontos ótimos.
* **ONNX Runtime + External Data (`mmap`) sem PyTorch:** Remover o import indireto de `torch`/`transformers` no `onnx_backend.py` (usando `tokenizers` em Rust diretamente) + gravar pesos em *external data* (`model.onnx` + `model.onnx.data`) derrubou o Peak RSS em `~220–280 MiB`. Em container **`PROF-T1-CONSTRAINED` (`1.0 vCPU`, `512 MB` hard cap sem swap)**:
  * `ONNX FP32` (`1215 MiB`) foi encerrado pelo OOM-killer (**exit `137`**).
  * `T1-ONNX-I8-DYN` (`335.2 MiB`) rodou estável com `cgroup_peak = 502.7 MiB`, `p50 = 53.0 ms` (**`2.42×`** mais rápido que `BASE-00`), `Cold-Start = 1548 ms` (**`5.1×`** mais rápido).
  * `T1-ONNX-I4` (`240.4 MiB`, `block_size=32`, `MatMulNBits + GatherBlockQuantized`) rodou com folga em **`466.6 MiB`** (`28.5%` do `BASE-00` eval RSS de `1639.5 MiB`; e cairá para `< 280 MiB` em Rust `core-rs` sem o floor de `~130 MiB` do Python/NumPy).
* **Compressão Vetorial (`artifacts/tier1_vector_compression_*_latest.json`):**
  * Vetores `INT8` simétricos (`256 B` em `256d` = **`12×`**; `128 B` em `128d` = **`24×`**) tiveram perda praticamente zero (`0.00 p.p.`), mantendo `99.83%` (`I8-DYN`) e `99.62%` (`I4`) de retenção de `Recall@5`.
  * Re-ranking híbrido **`1-bit Top-10 → INT8 Rescore`** recuperou **`+6.84 p.p.`** sobre o `1-bit` puro em `256d` (`91.62% → 98.46%` composta) e **`+12.11 p.p.`** em `128d` (`83.33% → 95.44%`), viabilizando busca em RAM a `32 B/vetor` (`96×` menor).

#### Detalhamento Fase 3 — Runtime Universal em Rust (`core-rs` / `lite-embed`, Zero Python)
* **Binários compilados:** `x86_64-unknown-linux-gnu` (**`4.4 MiB`** stripped) e `aarch64-unknown-linux-gnu` (**`3.9 MiB`** stripped, ELF ARM64 Raspberry Pi 4/5 via `scripts/cross_build_aarch64.sh`). Zero `unsafe`, zero `.unwrap()`/`.expect()`/`panic`.
* **Container Zero-Python (`scripts/run_rust_constrained_bench.sh`, `debian:bookworm-slim`, `1.0 vCPU`, sem swap):**
  * Em **`512 MB`**: `T1-RS-I8-256` e `T1-RS-I4-256` operam estáveis em **`356.1–356.3 MiB`** (`cgroup peak`) — redução de **`-147 MiB`** frente ao Python ORT (`502.7 MiB`) e **`21.7%`** do `BASE-00` eval (`1639.5 MiB`).
  * Em **`256 MB`**: ambos sofrem OOM (`exit 137`) por limite físico do modelo Tier 1 (`240 MiB` pesos INT4 + `~105 MiB` heap do `tokenizer.json` de `33.5 MB` / `262.144` tokens do Gemma 3).
* **Descoberta Crítica de *Cold-Start* (justificativa empírica da Fase 4):** O profiling interno do `lite-embed bench` mostrou que **`79%–82%` do *cold-start* (`1184–1576 ms`) vem exclusivamente do parse do `tokenizer.json` de `33.5 MB` (`262k` tokens)**, enquanto carregar o grafo ONNX no ORT (`Basic`) leva apenas `229–276 ms`! A poda de vocabulário (`262k → 16k–32k`) + destilação (`< 25 MB`) na **Fase 4 (`lite-edge`)** atacará diretamente ambos os pisos físicos (`< 80 ms` cold-start e `< 128 MB` RAM).

#### Detalhamento Fase 4 — Destilação Pareada GPU & Poda de Vocabulário (`lite-edge`, Tier 2)
* **Poda de Vocabulário (Zero `<unk>`, Preservação UTF-8 PT-BR/EN/CLI):**
  * `vocab_pruner.py` validado no BPE do Gemma 3 (`262.144 → 16.384` tokens, `31.84 → 0.84 MiB`, carga Rust `1272.1 ms → 65.4 ms` = `19.4×` mais rápido, `0 <unk>`, fertilidade `1.235×`).
  * No estudante vencedor (`T2-B v2`: `intfloat/multilingual-e5-small` com **todas as 12 camadas intactas**, MIT), a poda Unigram para **`8.192` tokens** PT-BR/EN/CLI reduziu o `tokenizer.json` para **`0.564 MiB`** e o tempo de carga em Rust para **`8.9 – 10.3 ms`** (**`175×`** mais rápido que o Gemma 262k!), mantendo `24,83M` parâmetros totais (`~12.4×` menor que o Professor).
* **Destilação Pareada na NVIDIA L4 (Colab, `3.90 CU` gastos de `200 CU`):** Corpus de **`155.835` pares (`311.670` textos)** estritamente disjunto dos 1.025 textos de benchmark (*zero data leakage*): Tatoeba PT-EN, TED Talks PT-EN, WikiMatrix PT-EN, All-NLI, CodeSearchNet, Wikipedia PT/EN e pares curados de CLI/IoT. Treinado com **inicialização Ridge Procrustes fechada** (`384 → 128`, `cos0 = 0.7873` na Época 0) + perda combinada **KL-Ranking ($\tau=0.05$) + Cosine + Relational MSE + MRL `64d`/`128d`** contra o Professor congelado `google/embeddinggemma-300m` (`BF16`).
* **Execução Estável em `PROF-T2-EDGE` (`0.5 vCPU`, `64 MB` hard cap sem swap, Zero-Python `core-rs` — sem alterar 1 linha do runtime Rust!):**
  * **`T2-RS-I4-128`** (`artifacts/models/tier2_student_int4`, **`16.67 MiB`** em disco): **`cgroup memory.peak = 33.20 MiB`** em `64 MB` (`33.01 MiB` em `128 MB` @ 1 vCPU), `Cold-Start = 82.0 ms` (`1 vCPU`) / `118.8 ms` (`0.5 vCPU`), `Warm p50 = 15.1 ms` (`1 vCPU`) / `17.3 ms` (`0.5 vCPU`). Retém **`97.0%` IOT `R@5`**, **`90.0%` CLI `R@5`**, **`92.99%` RAG `NDCG@10`** (`94.25%` do `BASE-00`), **`85.49` STS** (`96.28%` do `BASE-00`) e **`91.58%` de retenção composta** (`95.70%` em `Mean R@5`) usando vetores `128d INT8` (`128 B/vetor`, **`24×`** menor que `3072 B`). Modo híbrido `1-bit (16 B) → INT8` retém `89.99%` composta (`92.97%` `R@5`).
  * **`T2-RS-I8-128`** (`artifacts/models/tier2_student_int8`, `25.35 MiB` total / `24.78 MiB` ONNX): **`cgroup memory.peak = 44.57 MiB`** em `64 MB`, **`Warm p50 = 9.12 ms`** (`1 vCPU`) / **`9.28 ms`** (`0.5 vCPU`, sub-10ms em meio núcleo!), `Cold-Start = 82.2 ms`, `91.26%` composta (`97.0%` IOT `R@5`, `89.4%` CLI `R@5`).
* **Escala `1.000.000` pares — `T2-B v3` (`configs/tier2_distill_v3_1m.yaml`, Colab Tesla T4 High-RAM, `11.19 CU` gastos, `184.91 CU` restantes):**
  * **Corpus `1.000.000` pares (`2.000.000` textos) zero-leakage:** Tatoeba (`140k`), TED Talks (`120k`), WikiMatrix (`160k`), OpenSubtitles (`80k`), All-NLI triplets (`130k`), StackExchange Tech (`120k`), CodeSearchNet (`120k`), Natural Questions (`80k`), Wikipedia PT/EN (`150k`) e pares combinatórios de polaridade IoT/CLI (`17.160`). Vocabulário Unigram `10.240` tokens (`0.63 MiB`, carga Rust `10.9 ms`), 3 épocas (`FP16` Tensor Cores + `sdpa`, Teacher `FP32` memmap).
  * **`T2-RS-I4-128-V3`** (`artifacts/models/tier2_v3_int4`, **`17.20 MiB`** em disco, **`34.71 MiB`** `cgroup peak` em `64 MB` sem swap): elevou a retenção composta de `91.58%` para **`93.82%` (`+2.24 p.p.`)** e **`Mean Recall@5` para `98.07%`** (`IOT R@1 = 82.50%` [`90.16%` ret] / `R@5 = 98.00%`; `CLI NDCG@10 = 89.70%` [`93.16%` ret] / `R@5 = 94.38%`; `RAG NDCG@10 = 94.01%` [`95.29%` ret] / `R@5 = 98.89%`; `STS = 85.83` [`96.67%` ret]). **Todos os 4 domínios superam `90%` de retenção** em apenas `17.2 MiB`! Até o slice MRL **`64d INT8` (`64 B/vetor`, `48×` menor)** mantém `95.66%` de `Mean R@5` (`IOT 95.5%`, `CLI 92.5%`, `RAG 96.1%`).
  * **Sinergia Fase 5 (ESP32):** na mesma sessão GPU, pré-computado e baixado `artifacts/distillation/mcu_teacher_cache_v1.npz` (`60.000` frases curtas PT-BR/EN em `128d` `query`+`document`, `28 MiB`) para treinar o micro-estudante Tier 3 100% offline.

#### Detalhamento Fase 5 — Hardware Extremo: Tier 3 (`lite-mcu` / ESP32 em C11 Estático)
* **Arquitetura & Tokenização sem Dicionário (`configs/tier3_mcu_esp32.yaml`):**
  * Normalizador UTF-8 PT-BR/ASCII determinístico + hashing **`FNV-1a 32-bit`** assinado (`8.192` buckets, char 3/4-grams + word unigrams/bigrams com peso `2×` para preservar polaridade curta `"on/off"`, `"acende/apaga"`), seguido de **Residual TinyMLP `64 → 192 → 64`** treinado com **QAT `INT8` STE** offline na CPU local contra a geometria `128d` do `EmbeddingGemma` (`60.000` frases curtas + `1.353` frases IoT/sinônimos PT-BR/EN estritamente disjuntas + `40` lotes contrastivos de polaridade por época).
* **Orçamento Real de Hardware ESP32 / ESP32-S3 / ESP32-C3:**
  * **Flash (`.rodata` `lite_mcu_weights.bin` / `.h`):** **`537.06 KB`** (`549.952` bytes — **`2.308×`** menor que `BASE-00`), + código compilado `.text` da biblioteca C11 = **`7.57 KB`** (`lite_mcu.o` `6.294 B` + `lite_mcu_tok.o` `1.456 B`, `0 B` `.data`, `0 B` `.bss`).
  * **SRAM Estática (`arena_buf`):** **`1.400 bytes` (`1.37 KB`)** — **`250×`** abaixo do limite de `< 350 KB`! Verificado por `nm -u` com **zero símbolos de heap (`malloc`/`calloc`/`realloc`/`free`) e zero FPU (`libm`)**.
  * **Latência Host (`gcc -O3`, 10.000 execuções):** **`8.17 µs` (`0.0082 ms`)** por comando (**`15.696×`** mais rápido que `BASE-00`).
  * **Qualidade (`IOT-INTENT` 40 intenções, zero vocabulário/Transformer):** `INT8 (64 B/vec)`: **`R@1 = 54.50%`**, **`R@3 = 75.50%`**, **`R@5 = 80.50%`** (`80.90%` retenção vs `BASE-00`), `NDCG@10 = 72.01%`, Cross-lingual `R@1 = 52.50%`. `1-bit (8 B/vec, 384×)`: `R@5 = 61.00%`. Exemplo ESP-IDF (`esp32_iot_router`, 6 intenções canônicas PT-BR → EN em `384 B` SRAM): **6/6 roteados corretamente**, incluindo polaridade no mesmo cômodo (`office_lights_off` vs `office_lights_on`).

---

### 5.2. Registro de Paridade Numérica (Lab vs Runtime)

Todo exportador e novo runtime deve passar na verificação de paridade sobre 100 frases fixas de controle (PT-BR, EN, acentuação UTF-8, emojis, símbolos de terminal e strings vazias/longas):

| Transição Testada | Cosine Similarity Média | Cosine Similarity Mínima | Critério de Aprovação | Status |
| :--- | :---: | :---: | :---: | :---: |
| `PyTorch FP32` $\rightarrow$ `ONNX FP32` (`BS=1` & `BS=8` padding) | **`1.00000000`** | **`0.99999994`** *(max diff `4e-7`)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`verify_parity.py`) |
| `PyTorch FP32` $\rightarrow$ `ONNX INT8 Dynamic` (`MatMul+Gather`) | `0.98163208` | `0.94923446` *(batch `0.9290`)* | Documentado (PTQ quantizado) | ✅ Registrado (Fase 2.3) |
| `PyTorch FP32` $\rightarrow$ `ONNX INT4 b32` (`MatMulNBits+Gather`) | `0.97355004` | `0.94132787` *(batch **`0.99999995`**)* | Documentado (PTQ quantizado) | ✅ Registrado (Fase 2.3) |
| `PyTorch FP32` $\rightarrow$ `ONNX INT8 Static QDQ` (`128` calib) | `0.92292363` | `0.86164012` *(batch `0.99999994`)* | Documentado (PTQ quantizado) | ⚠️ Descartado (ver 5.3) |
| `ONNX FP32 (Python)` $\rightarrow$ `core-rs FP32 (Rust)` (`f32`/`i8`/`1-bit`) | **`1.00000000`** | **`0.99999994`** *(diff `0.0`, `0/25600` bit diffs)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`verify_parity.py`) |
| `ONNX INT4 b32 (Python)` $\rightarrow$ `core-rs INT4 (Rust)` (`f32`/`i8`/`1-bit`) | **`1.00000000`** | **`0.99999995`** *(diff `0.0`, `0/25600` bit diffs)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`verify_parity.py`) |
| `PyTorch T2 Student FP32` $\rightarrow$ `ONNX T2 FP32` (`BS=1` & `BS=8`) | **`1.00000000`** | **`0.99999990`** *(max diff `3.7e-7`)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`export_tier2_onnx.py`) |
| `ONNX T2 FP32 (Python)` $\rightarrow$ `core-rs T2 FP32 (Rust)` (`128d`) | **`1.00000000`** | **`0.99999995`** *(diff `2.8e-7`, `0/12800` bit diffs)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`verify_parity.py`) |
| `ONNX T2 INT4 b32 (Python)` $\rightarrow$ `core-rs T2 INT4 (Rust)` (`128d`) | **`1.00000000`** | **`0.99999995`** *(i8 diff **`0`**, **`0/12800`** bit diffs)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`verify_parity.py`) |
| `PyTorch T2-v3 FP32` $\rightarrow$ `ONNX T2-v3 FP32` (`1M`, `10k` vocab) | **`1.00000000`** | **`0.99999989`** *(max diff `3.5e-7`)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`export_tier2_onnx.py`) |
| `ONNX T2-v3 INT4 (Python)` $\rightarrow$ `core-rs T2-v3 INT4 (Rust)` (`128d`) | **`1.00000000`** | **`0.99999995`** *(i8 diff **`0`**, **`0/12800`** bit diffs)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`verify_parity.py`) |
| `ONNX T2 INT8 Dyn (Python L3)` $\rightarrow$ `core-rs T2 INT8 (Rust L1)` | `0.99815789` | `0.99071493` *(batch `0.9753`, ver 5.3)* | Documentado (fusão `DynamicQuantizeLinear`) | ⚠️ Preferir `INT4 b32` (paridade exata) |
| `PyTorch INT8 Sim` $\rightarrow$ `mcu-esp32 C Estático` (`100` probes, GCC & Clang ASan+UBSan) | **`1.00000000`** *(exato)* | **`1.00000000`** *(`Max Abs Diff = 0`, `0` bit diffs)* | **Bit-exact** (`Max Abs Diff == 0`) | ✅ Aprovado (`make test-san` & `test-clang`) |
| `core-rs CLI encode` $\rightarrow$ `core-rs HTTP /v1/embeddings` (`T2-v3 INT4`, `128d` & `64d b64`) | **`1.00000000`** | **`0.99999999`** *(`max diff 6e-8`)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`v0.2-B` + `64 MB` Docker `41.70 MiB` peak) |
| `core-rs CLI encode` $\rightarrow$ `Python PyO3 lite_embed` (`100` probes, `f32`/`i8`, Python `3.12`/`3.14` ABI3) | **`1.00000000`** | **`0.99999999`** *(`i8 max diff = 0`)* | Média $\ge 0.9999$, `i8 diff == 0` | ✅ Aprovado (`v0.2-C`, `75.89 MiB` RSS, `110.7 ms` cold, `12.7 ms` p50) |
| `PyTorch edge-v2 FP32` $\rightarrow$ `ONNX edge-v2 FP32` (`100` probes, `16.4k` vocab, `384d` native) | **`0.99999999`** | **`0.99999991`** *(max diff `3.7e-7`)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`export_tier2_onnx.py`, Apache-2.0) |
| `ONNX edge-v2 FP32/INT4 (Python)` $\rightarrow$ `core-rs edge-v2 (Rust)` (`100` probes, `384d`/`128d`, `BS=1`/`BS=8`) | **`1.00000000`** | **`0.99999995`** *(i8 diff **`0`**, **`0/38400`** bit diffs, `BS=8` `0.99999996`)* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ✅ Aprovado (`verify_parity.py`, `v0.3.0`) |
| `HF tokenizer.json` $\leftrightarrow$ `llama.cpp GGUF` (`sentencepiece.bpe.model`, PT-BR acentuado) | **Bit-exact** | **Bit-exact** *(ex: `[0, 37, 723, 12, 1076, 998, 185, 12216, 7, 48, 15483, 2]`)* | `0` token-ID mismatches | ✅ Aprovado (`spm_pruner.py` + `llama-tokenize`) |
| `ONNX edge-v2 FP32` $\rightarrow$ `GGUF F16 / Q8_0 / Q4_K_M / Q4_0` (`llama-server`, `95` probes) | **`0.9982`** (`F16`) / **`0.9945`** (`Q4_K_M`) | `0.9909` (`F16`) / `0.9872` (`Q4_K_M`) / `0.9543` (`Q4_0`) | `F16 ≥ 0.997`, `Quant ≥ 0.97` | ✅ Aprovado (`export_tier2_gguf.py`, `b13733`) |

---

### 5.3. Diário de Experimentos Descartados (Negative Results Log)
> Documentar experimentos que **falharam** ou degradaram demais a qualidade é tão importante quanto registrar sucessos, para evitar que futuras iterações repitam becos sem saída.

* **2026-12-23 — `T1-MRL-64` (`FP32`, `64d`):** Truncamento direto do EmbeddingGemma para `64d` caiu abaixo do Quality Gate Tier 1 de `95%` (`Retenção Composta = 92.65%`, `IOT R@1` caiu de `91.50%` para `79.50%`, margem `Top1-Top2` caiu de `0.1376` para `0.0855`). **Decisão:** Adotar `256d` e `128d` no Tier 1; reservar `64d` para modelos destilados dedicados nos Tiers 2/3.
* **2026-12-23 — `T1-ONNX-I8-STAT` (PTQ INT8 Estático QDQ calibrado em 128 amostras):** Outliers de ativação no backbone Gemma 3 causaram drift severo de paridade (`Cosine Média = 0.9229`, `Mínima = 0.8616`), reduzindo `IOT Margin` (`0.1376 → 0.1086`) e `RAG R@1` (`96.67% → 94.44%`), sem economia de RAM frente ao `INT8 Dynamic` (`349 MiB` vs `335 MiB`). **Decisão:** Descartado para Tier 1; usar `INT8 Dynamic` (latência) e `INT4 b32` (memória/disco + consistência exata de *batch*).
* **2026-12-23 — `T1-BIN-256` / `T1-BIN-128` (1-bit Binário Puro sem Re-ranking):** Em busca pura por distância de Hamming, `256d` (`32 B`) caiu para `91.62%` composta (`IOT R@1 = 77.0%`) e `128d` (`16 B`) colapsou para `83.33%–85.42%` (`IOT R@1 = 65.5%–72.0%`). **Decisão:** Não usar 1-bit puro como estágio único em Tier 1; usar sempre em **arquitetura híbrida (`Hamming Top-K → INT8 Rescore`)**, que recuperou `98.46%` em `256d` e `95.44%` em `128d`.
* **2026-12-23 — ONNX Protobuf monolítico (`use_external_data_format=False`) em modelos quantizados:** Empacotar `240–335 MiB` dentro do arquivo `.onnx` provocou duplicação de heap na desserialização protobuf (`Peak RSS = 697 MiB` no INT8 Dynamic vs `414 MiB` com *external data* `mmap`). **Decisão:** Padronizar *external data* (`model.onnx` + `model.onnx.data`) para habilitar `mmap` no ORT e no futuro `core-rs`.
* **2026-12-23 — `T2-DIST-SVD4-v1` (Sub-rede Gemma 3 podada de 24 → 4 camadas `[0,7,15,23]` + SVD `256d`, `21.4M` params, destilada em CPU sobre `12.763` amostras Tatoeba+domínio, 8 épocas):** Apesar de convergir no conjunto de validação (`val_cos128`: `-0.019 → 0.855`, `val_rel_mse`: `0.083 → 0.008`), falhou severamente nos benchmarks reais fora de distribuição (`IOT R@1 = 31.5%`, `R@5 = 59.5%`; `CLI NDCG@10 = 37.0%`, `R@5 = 48.1%`; `RAG NDCG@10 = 41.0%`, `R@5 = 51.7%`; `STS = 60.28`; retenção composta `45.25%`). **Causa raiz:** (1) remover 20 de 24 camadas + perda de `37%` de energia no SVD colapsou o fluxo residual na Época 0 (`val_cos = -0.019`, equivalente a pesos aleatórios); (2) `96.2%` do corpus era Tatoeba conversacional curto, insuficiente para reconstruir semântica técnica/CLI/IoT do zero em CPU. **Decisão:** Bloqueado pelo Gate de Qualidade (não exportar); pivotar para inicialização sem quebra de camadas pré-treinadas ou destilação com corpus/arquitetura adequada.
* **2026-12-23 — `T2-A` (Gemma 3 podado para 4 camadas `[0,7,15,23]` + SVD-384 `76.6%` energia, `23.6M` params, destilado na NVIDIA L4 sobre `155.725` pares por 8 épocas):** Evoluiu drasticamente sobre o experimento de CPU (`val_cos = 0.8265`, retenção composta `45.25% → 76.98%`, `RAG R@5 = 89.44%`, `STS = 84.65%`), mas ainda ficou abaixo dos gates da Fase 4 (`IOT R@5 = 85.0%`, `CLI R@5 = 81.25%`) por manter apenas 4 camadas com descontinuidade residual de profundidade (`24 → 4`). **Decisão:** Reprovado para produção; substituiu-se por arquitetura estudantil mais profunda e intacta (`T2-B`).
* **2026-12-23 — `T2-B v1` (`multilingual-e5-small` cortado de 12 → 8 camadas + `16k` Unigram, `20.88M` params, 6 épocas na L4):** Alcançou `88.27%` composta (`IOT R@5 = 94.50%`, `RAG NDCG@10 = 91.48%`, `STS = 95.13%`), ficando a apenas `~3 p.p.` do gate em `CLI R@5` (`86.88%`) devido ao corte das 4 camadas finais e à cabeça `384→128` inicializada aleatoriamente. **Decisão:** Corrigido no **`T2-B v2`** mantendo todas as **12 camadas intactas** + **vocabulário `8.192` tokens** + **inicialização Ridge Procrustes fechada**, fechando a Fase 4 em **`16.67 MiB`** (`INT4`) com **`91.58%` composta** e **`97.0%` IOT / `90.0%` CLI `R@5`**.
* **2026-12-23 — Paridade `ONNX INT8 Dynamic` entre Python ORT (`Level3`) e Rust `core-rs` (`Level1`):** O operador `DynamicQuantizeLinear` apresenta diferença de fusão entre níveis de otimização do grafo ORT (`mean_cos = 0.9982`, `min_cos = 0.9907`) além de sensibilidade à escala de ativação em *batch* (`0.9753`). Em contraste, **`T2-RS-I4-128` (`MatMulNBits + GatherBlockQuantized b32`)** atingiu paridade **`1.00000000` (`min = 0.99999995`, `0` diff `i8`, `0/12800` bit diffs)**, menor disco (`16.67 MiB` vs `25.35 MiB`), menor RAM (`33.2 MiB` vs `44.6 MiB`) e maior qualidade (`91.58%` vs `91.26%`). **Decisão:** Eleger **`T2-RS-I4-128`** como artefato padrão do Tier 2 e manter `T2-RS-I8-128` como variante opcional de latência sub-10ms.
* **2026-12-24 — `T3-MCU-64 v1` (Hash BoW `1×` peso + supervisão `64d` sem lotes contrastivos de polaridade):** Atingiu apenas `IOT R@1 = 44.0%`, `R@5 = 70.5%` porque tokens curtos de polaridade (`"on"`, `"off"`, `"acende"`, `"apaga"`) representavam apenas ~4% das features frente a 60+ char n-grams e `97%` dos lotes eram diálogos genéricos. **Decisão:** Aplicado peso `2×` em unigrams/bigrams de palavras + supervisão `KL-Ranking` contra a geometria `128d` do Teacher + `40` lotes contrastivos IoT/época + `hidden_dim = 192`, elevando `IOT R@1` em **`+10.5 p.p.` (`44.0% → 54.5%`)** e `IOT R@5` em **`+10.0 p.p.` (`70.5% → 80.5%`)** em apenas `537 KB` Flash e `1.4 KB` SRAM.
* **2026-12-27 — `v5 Checkpoint B` isolado (Estágio 2 `Listwise KL + MarginMSE` sobre `165.858` grupos `1+7` sem negativos globais *in-batch*):** Impulsionou `NanoMSMARCO_pt` (`52.94 → 55.57`) e `Banking77` (`74.53 → 75.09`), mas sofreu colapso anisotrópico em BEIR longo fora do domínio (`BEIR-3: 46.83 → 20.03`, `NFCorpus: 27.14 → 8.12`, `ArguAna: 51.59 → 20.41`) porque a loss listwise local não penaliza negativos aleatórios globais do corpus. **Decisão:** Não lançar `Checkpoint B` puro; interpolação linear **WiSE-FT (`0.80·A + 0.20·B`)** restaurou 100% da isotropia global de `A` e reteve os ganhos de `B`, batendo ambos (`MTEB-14: 69.23 → 69.38`, `BEIR-3: 46.83 → 47.01`, `XL-2: 87.72 → 87.82`, `NanoMSMARCO_pt: 52.94 → 53.62`).
* **2026-12-27 — `v5 Stage 3 QAT` misturado com `lw_loss` (hard-negatives):** Combinar a loss hard-negative durante o QAT puxou o modelo novamente para fora da geometria global (`post_qat_fp32` caiu para `90.31%` no interno). **Decisão:** Substituído por **Pure Multi-Scale MRL Self-Distillation QAT (`0.80·A + 0.20·B` congelado como professor FP32, zero `lw_loss`, `180k` textos balanceados)**, recuperando `+0.21` MTEB-14 (`+1.01` `NanoMSMARCO_pt`, `+0.58` `XL-2`, `+0.74%` interno `128d`) sobre PTQ INT4 sem nenhum drift.

---

## 6. Benchmarks Públicos Externos (MTEB v2 / BEIR / MASSIVE / MTEB(por)) vs. 9 Baselines de Mercado

Para validar nossos modelos publicados fora da suíte curada interna de 720 amostras, avaliamos os **artefatos exatos de produção** (`lite-embed-edge-v1`, `lite-embed-core-v1`, `lite-embed-mcu-v1`) contra **9 baselines públicos de mercado** usando **`mteb==2.28.16`** (`configs/public_mteb_benchmark.yaml`, reprodutível via `lab/src/lite_lab/eval/mteb_runner.py`, `public_resource_profiler.py` e `scripts/summarize_mteb.py`).

### 6.1. Protocolo Zero-Contaminação e Medição Justa

* **Higiene Zero-Contaminação:** `Tatoeba` foi **explicitamente excluído** da bateria pública porque `T2-B v3` usou `140k` pares `Tatoeba en-pt` no corpus de destilação. Todas as 12 tasks abaixo (`14` subsets avaliados) são 100% fora do treino.
* **Zero Handicap aos Competidores:** Cada baseline recebeu seus **prompts oficiais** recomendados pelo autor (`query:`/`passage:` no `multilingual-e5-small`, `Represent this sentence...` no `bge-small-en-v1.5` e `snowflake-arctic-embed-xs`, prompts oficiais de busca/STS no `embeddinggemma-300m`).
* **Paridade ONNX CPU ↔ CUDA Auditada:** As 7 primeiras tasks do `lite-embed-edge-v1 (INT4 128d)` foram cruzadas entre CPU local e ORT-CUDA (`T4`), confirmando diferença **`0.00`** até a segunda casa decimal (`Assin2STS 73.69`, `Assin2RTE 81.69`, `SICK-BR 76.06`, `Massive_por 61.05`, `Belebele 80.80`, `NanoMSMARCO 41.50`, `SciFact 46.92`).
* **Profiler Unificado de Recursos (`1 Thread`, `BS=1`, CPU Local):** Todos os 14 modelos foram perfilados sequencialmente na mesma máquina em subprocessos isolados (`OMP/OPENBLAS/MKL=1`, `local_files_only=True` no cold-start offline após cache, `VmHWM` Peak RSS real, e contagem de disco restrita **apenas** ao formato ativo de pesos + tokenizer, excluindo cópias duplicadas `.bin`/`.onnx`/`flax`/`tf` nos repos HF). Para nossos modelos, exibimos o runtime nativo de produção (Rust `core-rs` / C11) junto ao valor medido em Python (`Py:`).

![Public MTEB v2 Pareto Frontier](docs/assets/mteb_public_pareto.svg)

### 6.2. Leaderboard Geral (14 Subsets Oficiais MTEB v2 + Recursos Locais `1T`, `BS=1`)

| Model | License | Dim | Disk (MiB) | Peak RSS (MiB) | Cold-Start (ms) | Warm `p50` (ms) | PT Avg (6) | XL PT↔EN (2) | EN BEIR (3) | EN STS/Intent (3) | **Overall (14)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` | `Gemma` | `768` | `1,210.8` | `1,226.6` | `8,094.5` | `156.0` | `78.65` | `95.58` | `60.67` | `86.33` | `78.86` |
| **`lite-embed-core-v1 (INT4 256d)`** | `Gemma` | `256` | **`240.4`** | **`356.3`** *(Py: `414.2`)* | **`1,665.0`** *(Py: `1,759.8`)* | **`63.3`** *(Py: `122.5`)* | **`77.25`** | **`92.97`** | **`58.29`** | **`85.83`** | **`77.27`** |
| `Qwen/Qwen3-Embedding-0.6B` *(Teacher)* | `Apache-2.0` | `1024` | `~1,200` | — | — | — | `74.76` | `93.74` | `57.15` | `79.06` | `74.62` |
| `BAAI/bge-m3` *(Teacher)* | `MIT` | `1024` | `~2,270` | — | — | — | `76.43` | `92.41` | `49.50` | `79.29` | `73.56` |
| **`lite-embed-edge-v2 (GGUF F16 384d)`** | **`Apache-2.0`** | `384` | `54.1` | `93.7` *(llama)* | `352.7` | `27.4` | **`71.73`** | **`87.29`** | **`46.32`** | **`74.29`** | **`69.04`** |
| **`lite-embed-edge-v2 (GGUF Q8_0 384d)`** | **`Apache-2.0`** | `384` | `29.5` | `71.2` *(llama)* | `388.6` | `22.0` | `71.67` | `87.21` | **`46.34`** | `74.27` | **`69.01`** |
| **`lite-embed-edge-v2 (GGUF Q4_K_M 384d)`** ⭐ | **`Apache-2.0`** | **`384`** | **`22.2`** | **`65.2`** *(llama)* | `403.6` *(srv: `146.5`)* | `24.5` | **`71.70`** | **`87.27`** | **`46.09`** | **`74.21`** | **`68.97`** |
| **`lite-embed-edge-v2 (GGUF Q4_K_M 256d MRL)`** | **`Apache-2.0`** | `256` | **`22.2`** | **`65.2`** *(llama)* | `403.6` | `24.5` | `71.69` | `86.97` | `45.87` | `74.16` | **`68.85`** |
| `intfloat/multilingual-e5-small` | `MIT` | `384` | `470.0` | `981.4` | `8,260.3` | `33.7` | `72.06` | `87.17` | `45.96` | `72.80` | `68.78` |
| **`lite-embed-edge-v2 (GGUF Q4_0 384d)`** | **`Apache-2.0`** | `384` | **`19.4`** | `70.7` *(llama)* | `387.8` | **`18.7`** | `71.58` | `86.49` | `45.97` | `73.76` | **`68.74`** |
| **`lite-embed-edge-v2 (ONNX INT4 384d)`** ⭐ | **`Apache-2.0`** | **`384`** | **`18.6`** | **`40.0`** *(Py: `104.0`)* | **`94.1`** *(Py: `299.8`)* | **`15.5`** *(Py: `16.9`)* | **`71.54`** | **`86.70`** | **`45.79`** | **`73.88`** | **`68.69`** |
| **`lite-embed-edge-v2 (ONNX INT4 256d MRL)`** | **`Apache-2.0`** | `256` | **`18.6`** | **`40.0`** *(Py: `104.0`)* | **`94.1`** *(Py: `308.9`)* | **`15.5`** *(Py: `17.2`)* | `71.55` | `86.55` | `45.79` | `73.80` | **`68.65`** |
| **`lite-embed-edge-v2 (ONNX INT8 384d)`** | **`Apache-2.0`** | `384` | `28.6` | **`49.3`** *(Py: `113.6`)* | **`93.6`** *(Py: `316.4`)* | **`8.1`** *(Py: `9.9`)* | `71.44` | `86.53` | `45.42` | `73.65` | **`68.49`** |
| **`lite-embed-edge-v2 (GGUF Q4_K_M 128d MRL)`** | **`Apache-2.0`** | `128` | **`22.2`** | **`65.2`** *(llama)* | `403.6` | `24.5` | `71.50` | `85.44` | `44.20` | `73.66` | **`68.05`** |
| **`lite-embed-edge-v2 (ONNX INT4 128d MRL)`** | **`Apache-2.0`** | `128` | **`18.6`** | **`40.0`** *(Py: `104.0`)* | **`94.1`** *(Py: `295.1`)* | **`15.5`** *(Py: `17.4`)* | `71.06` | `84.47` | `44.29` | `73.05` | **`67.67`** |
| **`lite-embed-edge-v2 (GGUF Q4_0 128d MRL)`** | **`Apache-2.0`** | `128` | **`19.4`** | `70.7` *(llama)* | `387.8` | **`18.7`** | `71.15` | `84.39` | `43.93` | `73.11` | **`67.64`** |
| `ibm-granite/granite-embedding-107m-multilingual` | `Apache-2.0` | `384` | `217.6` | `946.5` | `7,684.6` | `54.4` | `67.96` | `88.68` | `47.01` | `71.82` | `67.26` |
| **`lite-embed-edge-v1 (INT4 128d)`** | `MIT + Gemma` | `128` | `17.2` | `34.7` *(Py: `99.3`)* | `83.2` *(Py: `292.9`)* | `15.7` *(Py: `24.8`)* | `69.37` | `80.07` | `36.72` | `72.36` | `64.55` |
| **`lite-embed-edge-v2 (ONNX INT4 64d MRL)`** | **`Apache-2.0`** | `64` | **`18.6`** | **`40.0`** *(Py: `104.1`)* | **`94.1`** *(Py: `315.6`)* | `15.5` *(Py: `17.1`)* | `69.27` | `77.98` | `37.92` | `69.80` | **`63.91`** |
| **`lite-embed-edge-v1 (INT8 128d)`** | `MIT + Gemma` | `128` | `26.2` | `45.6` *(Py: `107.1`)* | `84.6` *(Py: `296.9`)* | **`8.1`** *(Py: `13.7`)* | `68.72` | `79.42` | `35.44` | `72.17` | `63.86` |
| `paraphrase-multilingual-MiniLM-L12-v2` | `Apache-2.0` | `384` | `476.4` | `917.4` | `7,037.1` | `30.3` | `66.77` | `80.84` | `29.01` | `74.18` | `62.27` |
| **`lite-embed-edge-v1 (INT4 64d MRL)`** | `MIT + Gemma` | `64` | `17.2` | `34.7` *(Py: `99.2`)* | `83.2` *(Py: `294.9`)* | `15.7` *(Py: `24.9`)* | `66.58` | `69.68` | `29.69` | `69.07` | `59.65` |
| `BAAI/bge-small-en-v1.5 (EN)` | `MIT` | `384` | `128.2` | `682.7` | `5,874.4` | `35.8` | `54.57` | `51.22` | `54.87` | `79.46` | `59.49` |
| `static-similarity-mrl-multilingual-v1` | `Apache-2.0` | `1024` | `416.1` | `952.9` | `4,910.7` | `0.3` | `58.52` | `70.83` | `38.82` | `70.89` | `58.71` |
| `all-MiniLM-L6-v2 (EN)` | `Apache-2.0` | `384` | `87.4` | `627.1` | `6,024.6` | `16.4` | `50.27` | `43.77` | `48.80` | `76.34` | `54.61` |
| `minishlab/potion-multilingual-128M` | `MIT` | `256` | `512.5` | `2,438.1` | `6,368.9` | `0.03` | `53.90` | `64.30` | `34.20` | `66.40` | `53.84` |
| `snowflake-arctic-embed-xs (EN)` | `Apache-2.0` | `384` | `87.0` | `606.1` | `5,957.1` | `20.3` | `50.08` | `46.84` | `49.42` | `66.92` | `53.09` |

### 6.3. Detalhamento Granular por Task (Todos os 14 Subsets MTEB v2)

| Model | Assin2 STS | Assin2 RTE | SICK-BR | Massive PT | Belebele PT | NanoMS PT | Belebele PT→EN | Belebele EN→PT | SciFact | NFCorpus | ArguAna | STSB | Massive EN | Banking77 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` | `79.86` | `87.95` | `79.74` | `72.48` | `95.16` | `56.70` | `95.65` | `95.51` | `77.05` | `38.69` | `66.26` | `88.18` | `81.32` | `89.49` |
| **`lite-embed-core-v1 (INT4 256d)`** | `79.17` | `87.38` | `79.52` | `70.52` | `93.19` | `53.74` | `93.33` | `92.61` | `74.90` | `35.70` | `64.26` | `88.19` | `80.50` | `88.79` |
| `Qwen/Qwen3-Embedding-0.6B` *(Teacher)* | `74.39` | `79.70` | `76.77` | `63.53` | `94.25` | `59.90` | `94.18` | `93.29` | `68.88` | `35.29` | `67.27` | `84.60` | `71.95` | `80.63` |
| `BAAI/bge-m3` *(Teacher)* | `77.36` | `85.30` | `77.34` | `67.63` | `94.17` | `56.79` | `91.77` | `93.06` | `63.06` | `31.43` | `54.00` | `84.85` | `71.09` | `81.94` |
| **`lite-embed-edge-v2 (GGUF Q4_K_M 384d)`** ⭐ | `71.81` | `78.72` | `73.69` | **`62.73`** | **`89.91`** | **`53.34`** | **`87.35`** | **`87.19`** | **`62.11`** | **`26.12`** | **`50.05`** | `82.41` | **`65.29`** | **`74.93`** |
| `intfloat/multilingual-e5-small` | `73.26` | `79.03` | `75.36` | `60.12` | `90.61` | `53.96` | `90.49` | `83.86` | `65.50` | `30.18` | `42.20` | `84.11` | `63.86` | `70.44` |
| **`lite-embed-edge-v2 (ONNX INT4 384d)`** ⭐ | `71.35` | `78.24` | `73.48` | **`62.17`** | **`89.10`** | **`54.88`** | **`86.70`** | **`86.71`** | **`61.33`** | **`26.02`** | **`50.01`** | `82.00` | **`65.09`** | **`74.56`** |
| **`lite-embed-edge-v2 (ONNX INT4 256d MRL)`** | `71.37` | `78.34` | `73.54` | `62.09` | `89.03` | `54.91` | `86.44` | `86.65` | `61.18` | `26.20` | `50.00` | `81.93` | `64.96` | `74.50` |
| **`lite-embed-edge-v2 (ONNX INT8 384d)`** | `72.00` | `78.97` | `74.06` | `62.40` | `89.31` | `51.89` | `86.55` | `86.50` | `61.29` | `25.94` | `49.03` | `81.60` | `64.85` | `74.49` |
| **`lite-embed-edge-v2 (ONNX INT4 128d MRL)`** | `71.47` | `78.84` | `73.64` | `60.88` | `87.30` | `54.24` | `84.42` | `84.51` | `58.97` | `24.61` | `49.28` | `81.37` | `64.36` | `73.43` |
| `ibm-granite/granite-embedding-107m-multilingual` | `66.28` | `71.86` | `69.37` | `60.15` | `88.27` | `51.82` | `88.94` | `88.42` | `62.99` | `26.50` | `51.54` | `76.99` | `62.52` | `75.94` |
| **`lite-embed-edge-v1 (INT4 128d)`** | `73.69` | `81.69` | `76.06` | `61.05` | `82.25` | `41.50` | `81.49` | `78.66` | `46.92` | `18.16` | `45.07` | `78.82` | `65.25` | `73.02` |
| **`lite-embed-edge-v2 (ONNX INT4 64d MRL)`** | `71.30` | `80.05` | `73.40` | `57.87` | `82.58` | `50.43` | `78.08` | `77.88` | `51.63` | `18.67` | `43.46` | `79.19` | `60.75` | `69.45` |
| **`lite-embed-edge-v1 (INT8 128d)`** | `73.10` | `81.01` | `75.95` | `60.92` | `81.67` | `39.65` | `80.91` | `77.93` | `44.31` | `18.33` | `43.67` | `78.31` | `65.39` | `72.82` |
| `paraphrase-multilingual-MiniLM-L12-v2` | `71.46` | `81.82` | `76.20` | `58.31` | `81.17` | `31.64` | `80.34` | `81.35` | `34.73` | `16.75` | `35.54` | `84.41` | `64.07` | `74.06` |
| **`lite-embed-edge-v1 (INT4 64d MRL)`** | `72.38` | `80.82` | `75.04` | `56.77` | `73.11` | `41.36` | `72.41` | `66.95` | `37.66` | `13.07` | `38.35` | `77.76` | `60.60` | `68.86` |
| `BAAI/bge-small-en-v1.5 (EN)` | `56.61` | `60.82` | `60.40` | `44.25` | `69.70` | `35.62` | `63.51` | `38.92` | `70.05` | `34.33` | `60.22` | `85.87` | `70.76` | `81.76` |
| `static-similarity-mrl-multilingual-v1` | `62.51` | `65.78` | `64.66` | `53.39` | `72.75` | `32.05` | `72.82` | `68.85` | `49.59` | `22.76` | `44.10` | `79.94` | `59.81` | `72.93` |
| `all-MiniLM-L6-v2 (EN)` | `56.44` | `61.06` | `58.17` | `43.76` | `54.63` | `27.58` | `53.39` | `34.16` | `64.63` | `31.60` | `50.17` | `82.03` | `66.93` | `80.05` |
| `minishlab/potion-multilingual-128M` | `53.17` | `59.02` | `59.85` | `54.11` | `70.01` | `27.24` | `67.77` | `60.82` | `45.14` | `17.31` | `40.15` | `71.75` | `58.91` | `68.53` |
| `snowflake-arctic-embed-xs (EN)` | `54.13` | `59.22` | `56.08` | `39.97` | `60.08` | `30.99` | `55.55` | `38.14` | `63.90` | `30.96` | `53.41` | `69.98` | `59.28` | `71.51` |

### 6.4. Comparativo de Comandos Curtos / Intenções / STS (7 Tasks — Incluindo Tier 3 ESP32 `537 KB`)

| Model | Disk (MiB) | Peak RAM (MiB) | Warm `p50` (ms) | Assin2 STS | Assin2 RTE | SICK-BR | Massive PT | STSB | Massive EN | Banking77 | **Short-7 Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/embeddinggemma-300m` | `1,210.8` | `1,226.6` | `156.0` | `79.86` | `87.95` | `79.74` | `72.48` | `88.18` | `81.32` | `89.49` | `82.72` |
| **`lite-embed-core-v1 (INT4 256d)`** | `240.4` | `356.3` | `63.3` | `79.17` | `87.38` | `79.52` | `70.52` | `88.19` | `80.50` | `88.79` | **`82.01`** |
| `BAAI/bge-m3` *(Teacher)* | `~2,270` | — | — | `77.36` | `85.30` | `77.34` | `67.63` | `84.85` | `71.09` | `81.94` | `77.93` |
| `Qwen/Qwen3-Embedding-0.6B` *(Teacher)* | `~1,200` | — | — | `74.39` | `79.70` | `76.77` | `63.53` | `84.60` | `71.95` | `80.63` | `75.94` |
| `paraphrase-multilingual-MiniLM-L12-v2` | `476.4` | `917.4` | `30.3` | `71.46` | `81.82` | `76.20` | `58.31` | `84.41` | `64.07` | `74.06` | `72.90` |
| **`lite-embed-edge-v2 (GGUF Q4_K_M 384d)`** ⭐ | **`22.2`** | `65.2` | `24.5` | `71.81` | `78.72` | `73.69` | **`62.73`** | `82.41` | **`65.29`** | **`74.93`** | **`72.80`** |
| **`lite-embed-edge-v1 (INT4 128d)`** | `17.2` | `34.7` | `15.7` | `73.69` | `81.69` | `76.06` | `61.05` | `78.82` | `65.25` | `73.02` | `72.80` |
| **`lite-embed-edge-v2 (ONNX INT8 384d)`** | `28.6` | `49.3` | **`8.1`** | `72.00` | `78.97` | `74.06` | `62.40` | `81.60` | `64.85` | `74.49` | **`72.62`** |
| **`lite-embed-edge-v1 (INT8 128d)`** | `26.2` | `45.6` | **`8.1`** | `73.10` | `81.01` | `75.95` | `60.92` | `78.31` | `65.39` | `72.82` | `72.50` |
| **`lite-embed-edge-v2 (ONNX INT4 384d)`** ⭐ | **`18.6`** | **`40.0`** | `15.5` | `71.35` | `78.24` | `73.48` | `62.17` | `82.00` | `65.09` | `74.56` | **`72.41`** |
| `intfloat/multilingual-e5-small` | `470.0` | `981.4` | `33.7` | `73.26` | `79.03` | `75.36` | `60.12` | `84.11` | `63.86` | `70.44` | `72.31` |
| **`lite-embed-edge-v2 (ONNX INT4 128d MRL)`** | **`18.6`** | **`40.0`** | `15.5` | `71.47` | `78.84` | `73.64` | `60.88` | `81.37` | `64.36` | `73.43` | `72.00` |
| **`lite-embed-edge-v1 (INT4 64d MRL)`** | `17.2` | `34.7` | `15.7` | `72.38` | `80.82` | `75.04` | `56.77` | `77.76` | `60.60` | `68.86` | `70.32` |
| **`lite-embed-edge-v2 (ONNX INT4 64d MRL)`** | **`18.6`** | **`40.0`** | `15.5` | `71.30` | `80.05` | `73.40` | `57.87` | `79.19` | `60.75` | `69.45` | `70.29` |
| `ibm-granite/granite-embedding-107m-multilingual` | `217.6` | `946.5` | `54.4` | `66.28` | `71.86` | `69.37` | `60.15` | `76.99` | `62.52` | `75.94` | `69.02` |
| `BAAI/bge-small-en-v1.5 (EN)` | `128.2` | `682.7` | `35.8` | `56.61` | `60.82` | `60.40` | `44.25` | `85.87` | `70.76` | `81.76` | `65.78` |
| `static-similarity-mrl-multilingual-v1` | `416.1` | `952.9` | `0.3` | `62.51` | `65.78` | `64.66` | `53.39` | `79.94` | `59.81` | `72.93` | `65.57` |
| `all-MiniLM-L6-v2 (EN)` | `87.4` | `627.1` | `16.4` | `56.44` | `61.06` | `58.17` | `43.76` | `82.03` | `66.93` | `80.05` | `64.06` |
| `minishlab/potion-multilingual-128M` | `512.5` | `2,438.1` | `0.03` | `53.17` | `59.02` | `59.85` | `54.11` | `71.75` | `58.91` | `68.53` | `60.76` |
| `snowflake-arctic-embed-xs (EN)` | `87.0` | `606.1` | `20.3` | `54.13` | `59.22` | `56.08` | `39.97` | `69.98` | `59.28` | `71.51` | `58.60` |
| **`lite-embed-mcu-v1 (C11 INT8 64d)`** | **`0.524`** | **`0.0014`** | **`0.008`** | `50.74` | `62.46` | `54.88` | `39.29` | `51.52` | `40.48` | `45.18` | **`49.22`** |

### 6.5. Ablação Científica Completa & Evolução `edge-v1` → `edge-v2` (Apache-2.0, Multi-Teacher + WiSE-FT + QAT + GGUF)

| Etapa / Artefato | Licença | Dim | Disco | MTEB-14 | PT-6 | XL-2 | EN BEIR-3 | NanoMS PT | Int-720 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `edge-v1` (Gemma `128d`, `10k` vocab, ONNX INT4) | `MIT+Gemma` | `128` | `17.2 MiB` | `64.55` | `69.37` | `80.07` | `36.72` | `41.50` | `93.82%` |
| `edge-v2.0` (v4 `bge-m3` solo, `256d`, ONNX INT4) | `MIT` | `256` | `19.0 MiB` | `68.22` | `71.28` | `85.00` | `44.93` | `48.64` | `93.84%` *(INT4)* |
| `v5 Stage 1 (Ckpt A)` (`bge-m3 + Qwen3-0.6B`, FP32) | `Apache-2.0` | `384` | `108.0 MiB` | `69.23` | `71.77` | `87.72` | `46.83` | `52.94` | `94.89%` |
| `v5 Stage 2 (Ckpt B)` (`bge-reranker-v2-m3` 1+7, FP32) | `Apache-2.0` | `384` | `108.0 MiB` | `62.27` | `70.79` | `84.63` | `20.03` | `55.57` | `92.10%` |
| `v5 WiSE-FT (0.80A + 0.20B)` (FP32) | `Apache-2.0` | `384` | `108.0 MiB` | **`69.38`** | `71.90` | **`87.82`** | **`47.01`** | `53.62` | `94.57%` |
| `v5 PTQ sim-INT4` *(antes do QAT)* | `Apache-2.0` | `384` | `~19 MiB` | `68.74` | `71.26` | `86.67` | `46.39` | `50.76` | `94.44%` (`128d: 93.19%`) |
| `v5 QAT sim-INT4` *(depois do Pure Self-Distill QAT)* | `Apache-2.0` | `384` | `~19 MiB` | **`68.95`** | **`71.66`** | **`87.25`** | `46.15` | **`51.77`** | **`94.59%`** (`128d: 93.93%`) |
| **`edge-v2` Produção — ONNX INT4 (`MatMulNBits b32`)** ⭐ | **`Apache-2.0`** | **`384`** | **`18.6 MiB`** | **`68.69`** | **`71.54`** | **`86.70`** | **`45.79`** | **`54.88`** | **`94.30%`** (`256d: 94.46%`) |
| **`edge-v2` Produção — ONNX INT8 (Speed `8.1 ms`)** | **`Apache-2.0`** | `384` | `28.6 MiB` | **`68.49`** | `71.44` | `86.53` | `45.42` | `51.89` | **`94.70%`** |
| **`edge-v2` Produção — GGUF `F16` (`llama.cpp`)** | **`Apache-2.0`** | `384` | `54.1 MiB` | **`69.04`** | **`71.73`** | **`87.29`** | **`46.32`** | `53.12` | **`95.02%`** (`128d: 67.91`) |
| **`edge-v2` Produção — GGUF `Q8_0` (`llama.cpp`)** | **`Apache-2.0`** | `384` | `29.5 MiB` | **`69.01`** | `71.67` | `87.21` | **`46.34`** | `53.08` | **`95.04%`** (`128d: 67.90`) |
| **`edge-v2` Produção — GGUF `Q4_K_M` (`llama.cpp`)** ⭐ | **`Apache-2.0`** | **`384`** | **`22.2 MiB`** | **`68.97`** | **`71.70`** | **`87.27`** | **`46.09`** | `53.34` | **`95.08%`** (`128d: 68.05`!) |
| **`edge-v2` Produção — GGUF `Q4_0` (`llama.cpp`, b32)** | **`Apache-2.0`** | `384` | **`19.4 MiB`** | **`68.74`** | `71.58` | `86.49` | `45.97` | **`55.48`** | **`95.22%`** (`128d: 67.64`) |

#### Matriz Completa GGUF Quantização × Matryoshka (`384d → 256d → 128d → 64d`, `llama-server b13733`)

| Quantização GGUF | Disco | Mean Cos *(vs ONNX FP32)* | `1T` RSS / `p50` | **`384d`** | **`256d` MRL** | **`128d` MRL** | **`64d` MRL** | Δ (`384→128`) | Int-720 (`384d / 128d`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F16`** | `54.08 MiB` | `0.9982` | `93.7 MiB / 27.4 ms` | **`69.04`** | — | `67.91` | — | `-1.13` | `95.02% / 94.59%` |
| **`Q8_0`** | `29.47 MiB` | `0.9979` | `71.2 MiB / 22.0 ms` | **`69.01`** | `68.86` | `67.90` | `64.18` | `-1.11` | `95.04% / 94.65%` |
| **`Q4_K_M`** ⭐ | **`22.22 MiB`** | **`0.9945`** | **`65.2 MiB`** `/ 24.5 ms` | **`68.97`** | **`68.85`** | **`68.05`** | **`64.13`** | **`-0.92`** | `95.08% / 94.69%` |
| **`Q4_0`** *(bloco-32 QAT)* | **`19.35 MiB`** | `0.9773` | `70.7 MiB / `**`18.7 ms`** | **`68.74`** | `68.59` | `67.64` | `63.76` | `-1.10` | **`95.22%`** `/ 94.17%` |

#### Auditoria de Dispersão de Latência GGUF & Diagnóstico de Dequantização (`1T`, `BS=1`)

* **Hardware & Harness:** `AMD Ryzen 5 PRO 4650U` (Zen 2, `AVX2 + FMA + F16C`, sem `AVX-VNNI`/`AVX-512`, `L2 = 3 MiB`, `L3 = 8 MiB`), `llama-server b13733`, `-t 1`, `BS=1`, `5` warmups + `30` execuções cronometradas ciclando `6` prompts (`15–28` tokens) via [`lab/src/lite_lab/eval/public_resource_profiler.py`](lab/src/lite_lab/eval/public_resource_profiler.py) e [`configs/public_mteb_benchmark.yaml`](configs/public_mteb_benchmark.yaml), auditado adicionalmente em **4 rodadas balanceadas em quadrado latino** (`artifacts/mteb_v02/gguf_latency_variance_audit.json`).
* **Por que `Q4_K_M` (`22.22 MiB`, `24.5 ms`) é mais lento que `Q8_0` (`29.47 MiB`, `22.0 ms`) fora do ruído:**

| Quantização | Matrizes Lineares (`72` camadas = `100%` FLOPs) | Harness 30 runs *(6 prompts `15–28` tok)* `mean ± std` (`min–max`) | Prompt Fixo `15` tok (`n=80`) `p50` / `mean ± std` (`min–max`) | Prompt Fixo `88` tok (`n=40`) `p50` / `mean ± std` (`min–max`) |
| :--- | :--- | :---: | :---: | :---: |
| **`Q4_0`** (`19.35 MiB`) | `72/72` `Q4_0` *(100% bloco-32)* | `20.36 ± 3.96 ms` (`15.72–30.43`) | **`17.73 ms`** *(min `15.98`)* | **`69.35 ms`** *(min `67.02`)* |
| **`Q8_0`** (`29.47 MiB`) | `72/72` `Q8_0` *(100% bloco-32)* | `22.80 ± 3.92 ms` (`17.33–29.31`) | **`18.24 ms`** / `18.27 ± 0.75` (`17.02–21.81`) | **`77.57 ms`** / `77.99 ± 1.91` (**`75.76–84.24`**) |
| **`Q4_K_M`** (`22.22 MiB`) | **`54` `Q5_0` (`62.5%`) + `6` `Q6_K` (`16.7%`) + `6` `Q8_0` (`4.2%`) + `6` `Q4_K` (`16.7%`)** | `25.41 ± 4.42 ms` (`19.37–32.49`) | `20.05 ms` / `20.18 ± 0.98` (`18.95–26.48`) | `88.33 ms` / `88.25 ± 1.84` (**`85.72–92.42`**) |
| **`F16`** (`54.08 MiB`) | `72/72` `F16` | `27.46 ± 4.86 ms` (`21.02–36.04`) | `22.06 ms` / `22.33 ± 1.33` (`20.50–26.51`) | `94.88 ms` / `96.03 ± 3.49` (`92.72–105.61`) |

* **Diagnóstico microarquitetural:** O desvio padrão bruto das 30 execuções (`~3.9–4.9 ms`) é dominado pela variação de tamanho entre os 6 prompts do harness (`15` vs `28` tokens). Pareando cada prompt individualmente (`n=20`), **`Q4_K_M > Q8_0` ocorre em 6/6 prompts (`t = 6.61` a `13.84`)** e escala linearmente com o nº de tokens (`+1.89 ms` em `15` tok → `+4.28 ms` em `28` tok → `+10.75 ms` em `88` tok, sem sobreposição entre `max(Q8_0) = 84.24 ms` e `min(Q4_K_M) = 85.72 ms`). Como cada camada pesa `101–405 KiB` e cabe em cache L2/L3, o gargalo é desempacotamento de bits no `vec_dot` AVX2 (`Q5_0` extrai o 5º bit separado `qh` e `Q6_K` os planos `4+2`), enquanto `Q8_0` e `Q4_0` executam kernels bloco-32 diretos.

1. **Vitória sobre o `intfloat/multilingual-e5-small` (`470.0 MiB`, `68.78`):**
   * O artefato de produção **`lite-embed-edge-v2-q4_k_m.gguf` (`22.2 MiB`, Apache-2.0)** atingiu **`68.97`** Overall-14 (**`+0.19` acima do `e5-small` completo de `470 MiB`** em **`21.2×` menos disco!**), vencendo-o em `XL PT↔EN` (`87.27` vs `87.17`), `EN BEIR` (`46.09` vs `45.96`), e `Short-7` (`72.80` vs `72.31`).
   * O artefato **`lite-embed-edge-v2` ONNX INT4 (`18.6 MiB`, `40.0 MiB` RAM em Docker `64 MB` zero-swap)** alcançou **`68.69`** (`99.87%` do `e5-small` em **`25.2×` menos disco e `24.5×` menos RAM**), saltando **`+13.38` em `NanoMSMARCO_pt` (`41.50 → 54.88`)**, **`+14.41` em `SciFact` (`46.92 → 61.33`)**, e **`+4.94` em `ArguAna` (`45.07 → 50.01`)** frente ao `edge-v1`.
   * Mesmo em **`128d` MRL (`67.67`)**, supera o `ibm-granite/granite-embedding-107m-multilingual` (`67.26`, `217.6 MiB`); e em **`64d` MRL (`63.91`)**, supera o `paraphrase-multilingual-MiniLM-L12-v2` (`62.27`, `476.4 MiB`)!
2. **Arquitetura 100% Nativa para Ecossistema GGUF & SentenceTransformers:**
   * Eliminar a camada `2_Dense` (usando `384d` nativo com MRL `[64, 128, 256, 384]`) e podar `sentencepiece.bpe.model` em sincronia exata de offset Fairseq (`spm_pruner.py`) permitiu publicação simultânea de `SentenceTransformers` na raiz de `arthurhdr/lite-embed-edge-v2` e do repositório dedicado **`arthurhdr/lite-embed-edge-v2-GGUF`** com **100% de paridade de token IDs** no `llama.cpp` (`b13733`).
