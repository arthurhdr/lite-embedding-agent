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
| `T2-DIST-128` | T2 | Student Pruned Vocab INT8 (Rust) | 128 | *TBD* | *TBD* | *TBD* | *TBD* | `128 B` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | ⏳ Planejado (Fase 4) |
| `T3-MCU-64` | T3 | Hash-CNN/MLP INT8 Static C | 64 | *TBD* | `<0.5` | `<5` | *TBD* | `64 B / 8 B` | *TBD* | N/A | N/A | *TBD* | *TBD* | ⏳ Planejado (Fase 5) |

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
| `PyTorch INT8 Sim` $\rightarrow$ `mcu-esp32 C Estático` | *TBD* | *TBD* | **Bit-exact** (`Max Abs Diff == 0`) | ⏳ Pendente (Fase 5) |

---

### 5.3. Diário de Experimentos Descartados (Negative Results Log)
> Documentar experimentos que **falharam** ou degradaram demais a qualidade é tão importante quanto registrar sucessos, para evitar que futuras iterações repitam becos sem saída.

* **2026-12-23 — `T1-MRL-64` (`FP32`, `64d`):** Truncamento direto do EmbeddingGemma para `64d` caiu abaixo do Quality Gate Tier 1 de `95%` (`Retenção Composta = 92.65%`, `IOT R@1` caiu de `91.50%` para `79.50%`, margem `Top1-Top2` caiu de `0.1376` para `0.0855`). **Decisão:** Adotar `256d` e `128d` no Tier 1; reservar `64d` para modelos destilados dedicados nos Tiers 2/3.
* **2026-12-23 — `T1-ONNX-I8-STAT` (PTQ INT8 Estático QDQ calibrado em 128 amostras):** Outliers de ativação no backbone Gemma 3 causaram drift severo de paridade (`Cosine Média = 0.9229`, `Mínima = 0.8616`), reduzindo `IOT Margin` (`0.1376 → 0.1086`) e `RAG R@1` (`96.67% → 94.44%`), sem economia de RAM frente ao `INT8 Dynamic` (`349 MiB` vs `335 MiB`). **Decisão:** Descartado para Tier 1; usar `INT8 Dynamic` (latência) e `INT4 b32` (memória/disco + consistência exata de *batch*).
* **2026-12-23 — `T1-BIN-256` / `T1-BIN-128` (1-bit Binário Puro sem Re-ranking):** Em busca pura por distância de Hamming, `256d` (`32 B`) caiu para `91.62%` composta (`IOT R@1 = 77.0%`) e `128d` (`16 B`) colapsou para `83.33%–85.42%` (`IOT R@1 = 65.5%–72.0%`). **Decisão:** Não usar 1-bit puro como estágio único em Tier 1; usar sempre em **arquitetura híbrida (`Hamming Top-K → INT8 Rescore`)**, que recuperou `98.46%` em `256d` e `95.44%` em `128d`.
* **2026-12-23 — ONNX Protobuf monolítico (`use_external_data_format=False`) em modelos quantizados:** Empacotar `240–335 MiB` dentro do arquivo `.onnx` provocou duplicação de heap na desserialização protobuf (`Peak RSS = 697 MiB` no INT8 Dynamic vs `414 MiB` com *external data* `mmap`). **Decisão:** Padronizar *external data* (`model.onnx` + `model.onnx.data`) para habilitar `mmap` no ORT e no futuro `core-rs`.