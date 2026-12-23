# ARCHITECTURE.md — `lite-embedding-agent`

## 1. Visão Geral Técnica
O `lite-embedding-agent` é um ecossistema modular de compressão, destilação, avaliação e inferência universal de embeddings semânticos locais, derivado da família **EmbeddingGemma** (Apache 2.0 / Gemma Terms). O sistema é estritamente dividido em dois mundos desacoplados:

1. **Lab Pipeline (`lab/`):** Ambiente em Python voltado para pesquisa aplicada, benchmark reproduzível, truncamento Matryoshka (MRL), quantização pós-treinamento (PTQ), quantização consciente de treinamento (QAT), poda estruturada (*structured pruning*), destilação de conhecimento (*Knowledge Distillation*) e exportação de artefatos (`ONNX`, `GGUF`, `TFLite/ESP-DL`).
2. **Universal Runtime (`runtime/`):** Motores de inferência minimalistas, sem dependência de Python, focados em execução determinística, privada, offline e de baixíssimo consumo de memória/CPU para três categorias de hardware (**Tiers 1, 2 e 3**).

---

## 2. Arquitetura em Camadas de Hardware (The 3-Tier Strategy)

Como é fisicamente inviável rodar um Transformer de centenas de milhões de parâmetros com vocabulário massivo dentro da SRAM de um microcontrolador sem destruir a latência ou estourar memória, a arquitetura adota derivação progressiva a partir da mesma fonte semântica:

| Tier | Alvo de Hardware | Orçamento de RAM (Runtime) | Formato do Artefato | Estratégia de Modelo | Stack de Inferência |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (`lite-core`)** | PCs Low-End, Notebooks sem GPU, Mini-PCs, Raspberry Pi 4/5 | `50 MB – 250 MB` | `ONNX` (INT8/INT4) / `GGUF` + Binário 1-bit | EmbeddingGemma Base + MRL (`128d`/`256d`) + PTQ INT8/INT4 + Binary Packing | **Rust** (`ort` / `candle`) ou **C++** (`onnxruntime` / `llama.cpp`) |
| **Tier 2 (`lite-edge`)** | Raspberry Pi Zero 2W, Gateways Linux IoT, Containers restritos | `15 MB – 50 MB` | `ONNX` (INT8 Estático) | Modelo Aluno Destilado (`10M–30M` params) + Vocabulário Podado (`16k–32k` tokens) + MRL (`64d`/`128d`) | **Rust** / **C++** com SIMD (`ARM NEON` / `AVX2`) |
| **Tier 3 (`lite-mcu`)** | ESP32-S3 (8MB PSRAM) / ESP32 Clássico (520KB SRAM + Flash) | `< 512 KB SRAM` (`< 4 MB Flash/PSRAM`) | `.tflite` / `.espdl` (INT8 puro) + Header C | Arquitetura Ultra-Compacta Destilada (1D-CNN / TinyMLP / Subword Hashing BoW, `100K–1M` params, `64d` INT8/1-bit) | **C/C++ Embarcado** (`ESP-IDF` + `LiteRT Micro` / `ESP-DL`, zero `malloc`) |

---

## 3. Estrutura de Diretórios do Repositório

```text
lite-embedding-agent/
├── GEMINI.md                     # Governança, regras do agente, QA e workflows no Antigravity
├── CONTEXT.md                    # Motivação, filosofia, casos de uso e restrições de produto
├── ARCHITECTURE.md               # Especificação técnica, stack, contratos e estrutura (este arquivo)
├── DEFINITIONS.md                # Glossário técnico, matemático e convenções de código
├── ROADMAP.md                    # Fases, marcos, entregáveis e critérios estritos de Definition of Done
├── BENCHMARK.md                  # Protocolo científico de avaliação, métricas, hardware-alvo e tabelas
│
├── configs/                      # Configurações declarativas (YAML/TOML) para experimentos reproduzíveis
│   ├── baseline_gemma.yaml
│   ├── tier1_mrl_int8.yaml
│   ├── tier2_distill.yaml
│   └── tier3_mcu_intent.yaml
│
├── data/                         # Datasets locais (versionados via scripts/hashes, nunca blobs gigantes no Git)
│   ├── benchmarks/               # Pares PT-BR e EN (IoT, comandos CLI, assistente pessoal, STS/Retrieval)
│   └── calibration/              # Amostras representativas para calibração de quantização estática INT8
│
├── lab/                          # [PYTHON] Laboratório de Compressão, Destilação e Avaliação
│   ├── pyproject.toml            # Gerenciado via `uv` para determinismo e velocidade extrema
│   ├── src/
│   │   └── lite_lab/
│   │       ├── __init__.py
│   │       ├── baseline/         # Carregamento limpo do EmbeddingGemma original
│   │       ├── compression/      # MRL truncation, PTQ (INT8/INT4), Binary Quantization (1-bit), Pruning
│   │       ├── distillation/     # Pipeline Teacher-Student (MSE + Cosine + Contrastive Loss)
│   │       ├── tokenizer/        # Vocabulary pruning e subword/char-ngram hashing para Tiers 2 e 3
│   │       ├── exporters/        # Exportadores validados para ONNX, GGUF e LiteRT/C-headers
│   │       └── eval/             # Motor de benchmark (Recall@K, NDCG@10, Spearman, RSS RAM, Latência p50/p95)
│   └── tests/                    # Testes unitários e de paridade numérica (PyTorch vs ONNX vs Quantized)
│
├── runtime/                      # [RUST / C / C++] Motores de Inferência Universal e Busca Local
│   ├── core-rs/                  # Runtime principal em Rust para Tiers 1 e 2 (CLI + Lib + C-FFI)
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs            # API pública: encode(), encode_binary(), search_topk()
│   │       ├── tokenizer.rs      # Tokenizador rápido e leve sem dependências Python
│   │       ├── engine.rs         # Wrapper sobre ONNX Runtime / Candle com controle de threads/memória
│   │       ├── index.rs          # Índice vetorial flat/HNSW leve (Cosine FP32/INT8 + Hamming 1-bit)
│   │       └── cli.rs            # Binário CLI para scripting local, pipes Unix e automação
│   │
│   └── mcu-esp32/                # Runtime Tier 3 em C/C++ para ESP-IDF (ESP32 / ESP32-S3)
│       ├── CMakeLists.txt
│       ├── main/
│       │   ├── embed_engine.h    # Contrato estático em C sem alocação dinâmica
│       │   ├── embed_engine.c    # Inferência INT8 + Hash Tokenizer em buffer fixo
│       │   └── hamming_router.c  # Roteador de intenções IoT em microssegundos via POPCNT
│       └── test_host/            # Testes do código C compilados no PC (x86/ARM) antes do flash no ESP32
│
├── artifacts/                    # Modelos exportados, manifestos SHA256 e relatórios JSON de benchmark (gitignored)
└── scripts/                      # Automação: simulação de hardware restrito (Docker cgroups), build e CI
    ├── run_constrained_bench.sh  # Executa testes limitando CPU=1 core e RAM=256MB/512MB via Docker
    └── verify_parity.py          # Verifica desvio máximo (atol/rtol) entre Lab e Runtime
```

---

## 4. Decisões de Stack e Justificativas ("Os Porquês")

### 4.1. Por que separar `lab/` (Python) de `runtime/` (Rust + C)?
* **Python no Lab:** Todo o ecossistema moderno de manipulação de pesos do Gemma (`torch`, `transformers`, `safetensors`, `onnx`, `optimum`) vive em Python. Tentar fazer destilação ou poda fora de Python desperdiça meses de engenharia.
* **Zero Python no Runtime:** Apenas iniciar o interpretador Python + `torch` consome facilmente `300 MB – 600 MB` de RAM antes mesmo de carregar qualquer modelo. Isso inviabiliza completamente o uso em Raspberry Pi modesto, roteadores, containers leves, scripts instantâneos de terminal (CLI) e microcontroladores.
* **Rust no Runtime (Tiers 1 e 2):** Segurança de memória sem *Garbage Collector*, binários estáticos únicos de poucos megabytes, excelente suporte a SIMD (`AVX2`, `NEON`), integração madura com `ort` (ONNX Runtime) e `tokenizers`, além de exportar facilmente uma interface C (`extern "C"`) para qualquer outra linguagem.
* **C/C++ no Tier 3 (ESP32):** É a linguagem nativa do `ESP-IDF`, `ESP-DL` e `LiteRT Micro`, permitindo alocação estática em tempo de compilação (`arena buffer`) e controle total sobre SRAM vs PSRAM vs Flash (`mmap`/XIP).

### 4.2. Por que Matryoshka (MRL) + Quantização Binária/INT8 como primeira linha de ataque?
* Em tarefas de IoT, automação local e assistentes pessoais, o gargalo não é apenas **gerar** o embedding, mas **armazenar e buscar** milhares de vetores localmente.
* Reduzir um vetor de `768 dims × FP32 (3.072 bytes)` para `256 dims × INT8 (256 bytes)` reduz o índice em **12x**.
* Reduzir para `256 dims × 1-bit binário (32 bytes)` reduz o índice em **96x** e substitui multiplicação de ponto flutuante por instruções `XOR + POPCNT` na CPU, permitindo comparar dezenas de milhares de vetores em menos de 1 milissegundo até em hardware fraco.

### 4.3. Por que Poda de Vocabulário (*Vocabulary Pruning*) e *Hashing* nos Tiers 2 e 3?
* Em modelos pequenos, a matriz de embeddings de entrada (`vocab_size × hidden_dim`) frequentemente representa **40% a 70% de todos os parâmetros** do modelo (ex: `256.000 tokens × 768 dims` é gigantesco).
* Remover tokens raros/idiomas não utilizados (mantendo PT-BR, EN e sintaxe técnica/código) no Tier 2, ou substituir por *Character N-gram Hashing* no Tier 3, corta drasticamente o uso de Flash/RAM sem exigir camadas recorrentes pesadas.

---

## 5. Contratos de Interface Internos

### 5.1. Manifesto de Modelo Exportado (`model_manifest.json`)
Todo artefato gerado pelo `lab/` e consumido pelo `runtime/` **DEVE** ser acompanhado de um manifesto imutável:

```json
{
  "model_id": "lite-embed-t1-256d-int8",
  "tier": 1,
  "base_model": "EmbeddingGemma",
  "license": "Apache-2.0",
  "format": "onnx",
  "quantization": "int8_dynamic",
  "max_seq_length": 256,
  "embedding_dim": 256,
  "supports_mrl_dims": [64, 128, 256],
  "normalization": "l2",
  "binary_packing_supported": true,
  "sha256": "<hash-do-arquivo>",
  "benchmark_ref": "bench_2026_t1_v1"
}
```

### 5.2. Contrato do Runtime Core (Rust / CLI / FFI)
O motor universal expõe 3 operações fundamentais:
1. `encode_f32(texts: &[&str], dim: usize) -> Vec<Vec<f32>>` (Vetor normalizado L2, truncado via MRL se solicitado).
2. `encode_i8(texts: &[&str], dim: usize) -> Vec<Vec<i8>>` (Vetor escalado para economia de RAM).
3. `encode_bitpacked(texts: &[&str], dim: usize) -> Vec<Vec<u64>>` (Sinal binarizado empacotado em palavras de 64 bits para busca Hamming ultra-rápida).

### 5.3. Contrato do Runtime MCU (C Estático - Tier 3)
```c
// Zero malloc: toda memória temporária vive em `arena_buf` pré-alocado.
typedef struct {
    const uint8_t* model_weights;
    uint8_t* arena_buf;
    size_t arena_size;
    uint16_t embedding_dim;
} lite_mcu_ctx_t;

int lite_mcu_init(lite_mcu_ctx_t* ctx);
int lite_mcu_encode_i8(lite_mcu_ctx_t* ctx, const char* text, int8_t* out_vec);
int lite_mcu_encode_bits(lite_mcu_ctx_t* ctx, const char* text, uint32_t* out_bits);
uint16_t lite_mcu_hamming_distance(const uint32_t* a, const uint32_t* b, size_t words);
```

---

## 6. Fluxo de Dados End-to-End

1. **Ingestão e Baseline (`lab/eval`):** O EmbeddingGemma original roda sobre os datasets de referência em `data/benchmarks/`. Os resultados formam a linha de base imutável em `BENCHMARK.md`.
2. **Transformação (`lab/compression` ou `lab/distillation`):** Uma única técnica é aplicada por vez conforme definido em um arquivo `configs/*.yaml`.
3. **Verificação de Paridade (`scripts/verify_parity.py`):** O modelo exportado é testado contra o modelo PyTorch para garantir que a exportação não introduziu bugs silenciosos de normalização, *pooling* ou tokenização.
4. **Empacotamento e Teste Restrito (`runtime/` + Docker cgroups):** O artefato roda no binário nativo sob limites estritos de CPU e RAM, coletando latência (`p50`, `p95`, `p99`), pico de memória RSS e qualidade semântica (`Recall@5`, `NDCG@10`).