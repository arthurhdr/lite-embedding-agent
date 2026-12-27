# ROADMAP.md — Plano de Execução e Critérios de Done

Este roadmap organiza o desenvolvimento do `lite-embedding-agent` de forma incremental e pragmática (**Top-Down: Baseline → Tier 1 → Runtime Universal → Tier 2 → Tier 3**). Nenhum marco futuro deve ser iniciado antes que todos os critérios de *Definition of Done (DoD)* do marco atual estejam verdes.

---

## Visão Geral dos Marcos (Timeline Lógica)

* **[CONCLUÍDO] Fase 0 — Fundação, Governança e Ambiente Reproduzível**
* **[CONCLUÍDO] Fase 1 — Baseline Científico e Suíte de Benchmark (`lite-lab`)**
* **[CONCLUÍDO] Fase 2 — Compressão Tier 1 (MRL + Quantização INT8/INT4 + Binário 1-bit)**
* **[CONCLUÍDO] Fase 3 — Runtime Universal em Rust (`core-rs`) & CLI Instantâneo**
* **[PRÓXIMO] Fase 4 — Compressão Extrema Tier 2 (Poda de Vocabulário + Destilação Professor-Aluno)**
* **Fase 5 — Hardware Extremo Tier 3 (Micro-Modelo + Runtime C Estático para ESP32)**
* **Fase 6 — Ecossistema, Empacotamento Multiplataforma e Release Aberto**

---

## Detalhamento das Fases e Critérios de Done (DoD)

### Fase 0: Fundação, Governança e Ambiente Reproduzível
**Objetivo:** Preparar a estrutura do repositório do zero, configurar o ambiente Python (`uv`), workspace Rust (`cargo`) e containers Docker com restrição de hardware (`cgroups`) para simular dispositivos fracos localmente.

* **Tarefas:**
  * [x] Inicializar estrutura de pastas conforme `ARCHITECTURE.md`.
  * [x] Configurar `lab/pyproject.toml` com linters (`ruff`), tipagem (`mypy`/`pyright`) e `pytest`.
  * [x] Configurar `runtime/core-rs/Cargo.toml` com `clippy` estrito e testes base.
  * [x] Criar `scripts/run_constrained_bench.sh` usando Docker (`--cpus="1.0" --memory="512m"` e `--memory="128m"`).
* **Definition of Done (DoD):**
  * [x] `pytest` e `cargo test` executam sem erros em ambiente limpo.
  * [x] Container restrito falha intencionalmente se um processo tentar alocar mais RAM que o teto estipulado.

---

### Fase 1: Baseline Científico e Suíte de Benchmark
**Objetivo:** Construir a régua de medição imutável antes de alterar um único peso do EmbeddingGemma.

* **Tarefas:**
  * [x] Curar e estruturar `data/benchmarks/` com 4 subconjuntos enxutos e rápidos de rodar em CPU (`720` amostras totais na v1):
    1. `iot_intents_pt_en` (`200` queries / `40` intenções — Roteamento de comandos Smart Home / IoT).
    2. `cli_scripting_pt_en` (`160` queries / `40` snippets — Busca de logs, comandos shell e ferramentas de sistema).
    3. `personal_rag_pt_en` (`180` queries / `45` notas — Perguntas e trechos curtos de notas/documentação pessoal).
    4. `sts_sanity_pt_en` (`180` pares graduados — Similaridade semântica geral para controle de regressão).
  * [x] Implementar carregador limpo do EmbeddingGemma original em `lab/src/lite_lab/baseline/`.
  * [x] Implementar coletor automatizado de métricas (`Recall@1`, `Recall@5`, `NDCG@10`, `Spearman`, `Latência p50/p95`, `Tamanho em Disco`, `Peak RSS`).
* **Definition of Done (DoD):**
  * [x] Comando único gera relatório JSON em `artifacts/` e preenche a tabela de **Baseline Oficial** no `BENCHMARK.md`.
  * [x] Semente aleatória (`seed`) e hashes dos datasets travados para 100% de reprodutibilidade.

---

### Fase 2: Compressão Tier 1 (`lite-core` no Lab)
**Objetivo:** Espremer o máximo de eficiência do EmbeddingGemma original sem precisar treinar uma arquitetura nova do zero.

* **Tarefas:**
  * [x] Implementar e avaliar **Truncamento Matryoshka (MRL)** em `512d`, `256d`, `128d` e `64d` com re-normalização L2.
  * [x] Exportar para **ONNX** validando paridade numérica contra PyTorch (`Cosine Parity >= 0.9995`).
  * [x] Aplicar **Quantização INT8** (dinâmica e estática calibrada) e **INT4** sobre o grafo exportado.
  * [x] Implementar **Binary Quantization (1-bit)** + re-ranking opcional híbrido (`Hamming Top-K -> INT8 Rescore`).
* **Definition of Done (DoD):**
  * [x] Tabela comparativa completa no `BENCHMARK.md` isolando o impacto de cada técnica.
  * [x] Ao menos uma variante Tier 1 retém **$\ge 95\%$ do `Recall@5`** do baseline consumindo **$\le 30\%$ da RAM** e reduzindo o tamanho do índice vetorial em pelo menos **12x** (`T1-ONNX-I4-256`: `99.62%` retenção `R@5`, `28.5%` da RAM eval do baseline em `PROF-T1-CONSTRAINED`, `12x` menor em `256d INT8` e `24x` em `128d INT8`; `T1-HYB-256`: `99.48%` retenção `R@5`, `96x` menor no índice hot 1-bit).

---

### Fase 3: Runtime Universal em Rust (`core-rs`) & CLI Local
**Objetivo:** Eliminar o Python da inferência, entregando um binário nativo rápido para PCs antigos, scripting de terminal e Raspberry Pi.

* **Tarefas:**
  * [x] Implementar carregamento do `model_manifest.json`, tokenizador nativo e motor de inferência em `runtime/core-rs/`.
  * [x] Implementar operações SIMD/nativas para `L2 Norm`, `Dot Product (FP32/INT8)` e `Hamming Distance (XOR + POPCNT)`.
  * [x] Criar o utilitário de linha de comando `lite-embed` com subcomandos: `encode`, `index`, `query` e `route` (lendo de `stdin`/pipes Unix) + `bench`.
  * [x] Validar execução dentro do container restrito (`1 vCPU`, `512 MB` RAM aprovado em `356 MiB`; `256 MB` documentado como limite físico do vocabulário 262k do Tier 1 → alvo da Fase 4).
* **Definition of Done (DoD):**
  * [x] Paridade de saída entre `lite-lab` (Python) e `core-rs` (Rust) verificada por teste automatizado (`Cosine = 1.00000000`, `min = 0.99999994`, `0/25.600` bit diffs em 1-bit e `max diff = 0` em `i8`).
  * [x] Métricas reais de cold-start e RAM residente em Rust zero-Python registradas no `BENCHMARK.md` (`356 MiB` `cgroup peak` em `512 MB`, `59.6 ms` `p50` em 1 vCPU; diagnosticado que `~80%` do cold-start vem do `tokenizer.json` de `33.5 MB` / `262k` tokens — validando a Fase 4 para `< 80 ms` cold-start e `< 200 MB` RAM).
  * [x] Cross-compilação funcional para `x86_64` (`4.4 MiB`) e `aarch64` (`3.9 MiB` Raspberry Pi via `scripts/cross_build_aarch64.sh`).

---

### Fase 4: Destilação e Poda de Vocabulário — Tier 2 (`lite-edge`)
**Objetivo:** Reduzir drasticamente a contagem de parâmetros (`10M – 30M`) para rodar com folga em `15 MB – 50 MB` de RAM em dispositivos Edge Linux e daemons permanentes.

* **Tarefas:**
  * [x] Implementar `Vocabulary Pruner` reduzindo o vocabulário original para `~16.384` (Gemma BPE: `31.84 → 0.84 MiB`, `0 <unk>`) e `8.192` tokens (E5 Unigram: `0.564 MiB`, carga Rust `8.9–10.3 ms`) focados em PT-BR, EN e sintaxe técnica.
  * [x] Construir pipeline de **Knowledge Distillation** em `lab/src/lite_lab/distillation/` (EmbeddingGemma como Professor congelado -> Modelo Estudante compacto), combinando *Cosine Embedding Loss* + *Relational Similarity Loss* + *KL-Ranking Loss ($\tau=0.05$)* + *MRL `64d`/`128d`* + inicialização *Ridge Procrustes* (GPU Colab L4 sobre `155.835` pares disjuntos).
  * [x] Exportar o estudante para ONNX (`INT4 b32` e `INT8 Dynamic`, *external data* `mmap`) via `export_tier2_onnx.py` e plugá-lo diretamente no `core-rs` sem alterar a arquitetura do runtime (paridade `1.00000000`, `0/12800` bit diffs em `INT4`).
* **Definition of Done (DoD):**
  * [x] Artefato final do modelo `< 25 MB` em disco (`T2-RS-I4-128-V3`: **`17.20 MiB`** completo com tokenizador `10.240` e manifesto — **`70.4×`** menor que `BASE-00`; v2 `16.67 MiB`).
  * [x] Execução estável em container de `64 MB – 128 MB` de RAM (`PROF-T2-EDGE`, `0.5 vCPU`, sem swap: **`cgroup memory.peak = 34.71 MiB`** em `64 MB`, `cold-start = 83.2 ms` @ 1 vCPU) com `Recall@5 >= 90%` nos benchmarks de IoT (**`98.00%`**, `R@1 82.50%`) e CLI (**`94.38%`**, `NDCG@10 89.70%`), `RAG NDCG@10 = 94.01%` (`95.29%` retenção, `R@5 = 98.89%`) e **`93.82%` retenção composta** (`98.07%` retenção `Mean R@5`).

---

### Fase 5: Hardware Extremo — Tier 3 (`lite-mcu` / ESP32)
**Objetivo:** Levar roteamento semântico e embeddings ultra-compactos para microcontroladores em C puro/estático.

* **Tarefas:**
  * [x] Projetar tokenizador sem dicionário baseado em *Character N-gram Hashing* (`FNV-1a` assinado, char 3/4-grams + word 1/2-grams 2× com folding UTF-8 PT-BR) idêntico em Python (`lab/src/lite_lab/mcu/hash_tokenizer.py`) e C (`runtime/mcu-esp32/src/lite_mcu_tok.c`).
  * [x] Treinar micro-estudante (`Hash BoW + Residual TinyMLP 64→192→64` QAT `INT8` simétrico, saída `64d INT8` = `64 B` / `64-bit` binário = `8 B`) destilado offline do Professor nos domínios de intenções IoT/comandos curtos (`IOT R@5 = 80.50%`, `R@1 = 54.50%`).
  * [x] Implementar `runtime/mcu-esp32/` com `arena_buf` estático (`1.400 B`, zero `malloc`, zero FPU), testes em host x86 (`gcc` e `clang -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined`) e projeto exemplo completo `ESP-IDF` (`examples/esp32_iot_router/`, `6/6` intenções PT-BR→EN roteadas corretamente).
* **Definition of Done (DoD):**
  * [x] Zero alocação dinâmica de heap na rota de inferência (auditado via `nm -u` em `lite_mcu.o`/`lite_mcu_tok.o`: zero `malloc`/`free`, zero `libm`, `.text = 7.57 KB`, `.data = 0 B`, `.bss = 0 B`).
  * [x] Consumo de SRAM `< 350 KB` (**`1.37 KB` (`1.400 B`)** — `250×` abaixo do teto!) e Flash dentro do orçamento de um ESP32/ESP32-S3 (**`537.06 KB`** `.rodata`, sem PSRAM).
  * [x] Paridade bit-a-bit entre o simulador inteiro no Python/Host e o código C embarcado (**`Max Abs Diff == 0`**, **`0` bit mismatches** nos 100 probes fixos sob GCC 16 e Clang com ASan+UBSan).

---

### Fase 6: Empacotamento, Documentação Pública e Release (`v0.1.0`)
**Objetivo:** Tornar o projeto fácil de consumir por qualquer desenvolvedor em 2 minutos, com rigor de produção, compliance jurídico e artigo técnico publicável.

* **Tarefas:**
  * [x] Configurar governança, licenciamento transparente (`LICENSE` Apache-2.0, `NOTICE`, `MODEL_LICENSE_NOTICE.md` Gemma Terms, `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`) e CI/CD multi-linguagem (`.github/workflows/ci.yml` + `release.yml` para binários `x86_64-linux`, `aarch64-linux`, `x86_64-macos`, `aarch64-macos`, `x86_64-windows` + `SHA256SUMS.txt`).
  * [x] Publicar pesos otimizados dos Tiers 1, 2 e 3 + suíte de benchmark (`720` amostras) no Hugging Face Hub (`arthurhdr/lite-embed-{core,edge,mcu}-v1` e `arthurhdr/lite-embed-bench-pt-en`) com `model_manifest.json`, Model Cards completos e Collection oficial via `scripts/publish_hf.py`.
  * [x] Gerar gráficos reprodutíveis da **Fronteira de Pareto** (*RAM × Latência × Qualidade*, *Cold-Start* e *Ablação de Destilação*) via `scripts/plot_pareto.py`, publicar `README.md` de produção e Technical Report (`docs/paper/technical_report.md` e `lite_embedding_agent_v0_1.tex`).

---

### Evolução Contínua Pós-`v0.1.0` (`v0.2.0` → `v1.0.0`)
* **`v0.2.0` (Benchmark Público, Ergonomia & SDK — Concluída):**
  * [x] Benchmark público externo zero-contaminação **MTEB v2 / BEIR / MASSIVE / MTEB(por)** (12 tasks / 14 subsets, `Tatoeba` excluído) contra **9 baselines reais de mercado** + profiler unificado `1T BS=1` (`BENCHMARK.md §6`, `docs/assets/mteb_public_pareto.svg`, Model Cards HF atualizados).
  * [x] Ergonomia zero-fricção (`lite-embed pull <alias>` + `--with-ort` com verificação SHA-256 + detecção automática ORT em 6 camadas + `lite-embed models` + `--model <alias>`).
  * [x] Servidor HTTP OpenAI-compatible ultra-leve (`lite-embed serve`, `/v1/embeddings` `float`/`base64` + `/v1/models` + `/health`, **`41.70 MiB` `cgroup memory.peak`** em container `64 MB` zero-swap, `15.90 ms` HTTP `p50`, paridade `1.00000000`).
  * [x] Bindings Python nativos sem PyTorch (**PyO3 `abi3-py39` / `maturin`** — `runtime/py-lite-embed/`, zero dependências Python, **`75.89 MiB` Peak RSS**, **`110.7 ms` cold-start**, **`12.7 ms` p50**, paridade `i8 diff = 0` em 100 probes + CI/wheels multi-plataforma).
* **`v0.3.0` (`lite-embed-edge-v2` Apache-2.0 Multi-Teacher + WiSE-FT + QAT INT4 + Native GGUF — Concluída):**
  * [x] Novo modelo Tier 2 **100% Apache-2.0 (`arthurhdr/lite-embed-edge-v2`)** em arquitetura pura `XLMRobertaModel` `384d` nativo (zero `2_Dense`) com ensemble adaptativo **`BAAI/bge-m3` (MIT) + `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0)** + hard negatives `1+7` pontuados por **`BAAI/bge-reranker-v2-m3`** + fusão **`WiSE-FT (0.80A + 0.20B)`** + **QAT INT4 Block-32 de *Self-Distillation* Pura** + tokenizador dual sincronizado (`tokenizer.json` + `sentencepiece.bpe.model` `16.384`, 100% paridade de IDs no `llama.cpp`).
  * [x] Distribuição nativa **GGUF** em repositório dedicado **`arthurhdr/lite-embed-edge-v2-GGUF`** (`F16`, `Q8_0`, `Q4_K_M`, `Q4_0`, `gguf_manifest.json`, pronto para `ollama pull hf.co/arthurhdr/lite-embed-edge-v2-GGUF:Q4_K_M`), auditado via `llama-server --embedding` (`Q4_K_M mean_cos = 0.9945`, `F16 = 0.9982`).
  * [x] Validação pública MTEB v2 (14 subconjuntos): **`GGUF Q4_K_M (22.2 MiB)` = `68.97` (SUPEROU o `intfloat/multilingual-e5-small` inteiro de `470 MiB` [`68.78`] em `21.2×` menos disco!)**; **`ONNX INT4 (18.6 MiB, 40.0 MiB RAM em 64 MB zero-swap)` = `68.69` (`384d`) / `68.65` (`256d`) / `67.67` (`128d`, bate `granite-107m`!) / `63.91` (`64d`, bate `paraphrase-mMiniLM`!)**; **`ONNX INT8 (28.6 MiB)` = `68.49` em `8.1 ms` p50**; paridade Python ORT ↔ Rust `core-rs` **`1.00000000` (`0/38.400` bit diffs)**.
  * [x] Atualização de aliases `lite-embed pull edge-int4` -> `edge-v2` (`384d` Apache-2.0, mantendo `edge-v1-int4` para reprodutibilidade), fix `manylinux_2_28` no `release.yml`, Model Cards HF (ONNX + GGUF + SentenceTransformers) e `BENCHMARK.md` atualizados.
* **`v0.4.0` → `v1.0.0` (Produção Congelada & Hardware Físico):** Telemetria em hardware físico (RPi / ESP32-S3 mW), índice persistente `sqlite-vec` + FTS5, 1D-CNN INT8 embarcada no Tier 3 e API estável de longa duração (`core-rs` + `mcu-esp32` + Python SDK + OpenAI-compat server).