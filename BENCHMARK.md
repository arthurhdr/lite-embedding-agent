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
| `T1-MRL-256` | T1 | FP32 + MRL Slice + L2 | 256 | *TBD* | *TBD* | *TBD* | *TBD* | `1024 B` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | ⏳ Planejado (Fase 2) |
| `T1-ONNX-I8` | T1 | ONNX INT8 + MRL 256 (Rust) | 256 | *TBD* | *TBD* | *TBD* | *TBD* | `256 B` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | ⏳ Planejado (Fase 2/3) |
| `T1-BIN-256` | T1 | ONNX INT8 + Binary 1-bit Out | 256 | *TBD* | *TBD* | *TBD* | *TBD* | `32 B` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | ⏳ Planejado (Fase 2/3) |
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

---

### 5.2. Registro de Paridade Numérica (Lab vs Runtime)

Todo exportador e novo runtime deve passar na verificação de paridade sobre 100 frases fixas de controle (PT-BR, EN, acentuação UTF-8, emojis, símbolos de terminal e strings vazias/longas):

| Transição Testada | Cosine Similarity Média | Cosine Similarity Mínima | Critério de Aprovação | Status |
| :--- | :---: | :---: | :---: | :---: |
| `PyTorch FP32` $\rightarrow$ `ONNX FP32` | *TBD* | *TBD* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ⏳ Pendente |
| `ONNX FP32 (Python)` $\rightarrow$ `core-rs FP32 (Rust)` | *TBD* | *TBD* | Média $\ge 0.9999$, Mín $\ge 0.9995$ | ⏳ Pendente |
| `PyTorch INT8 Sim` $\rightarrow$ `mcu-esp32 C Estático` | *TBD* | *TBD* | **Bit-exact** (`Max Abs Diff == 0`) | ⏳ Pendente |

---

### 5.3. Diário de Experimentos Descartados (Negative Results Log)
> Documentar experimentos que **falharam** ou degradaram demais a qualidade é tão importante quanto registrar sucessos, para evitar que futuras iterações repitam becos sem saída.

* *(Nenhum experimento descartado registrado ainda — preencher durante as Fases 2, 4 e 5 com data, hipótese, motivo da falha e métrica afetada).*