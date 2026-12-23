# DEFINITIONS.md — Dicionário Técnico e Convenções do Projeto

Este documento padroniza a nomenclatura matemática, arquitetural e de código dentro do `lite-embedding-agent`. Tanto desenvolvedores humanos quanto agentes de IA **DEVEM** usar estes termos de maneira consistente em variáveis, logs, commits e documentação.

---

## 1. Entidades Centrais do Projeto

* **`lite-lab` (`lab/`)**: Subsistema em Python responsável exclusivamente por experimentação offline, compressão, destilação, poda de vocabulário, exportação de modelos e execução da suíte científica de benchmarks. Nunca vai para o dispositivo final.
* **`lite-runtime` (`runtime/`)**: Subsistema em Rust (Tiers 1 e 2) e C/C++ (Tier 3) responsável pela inferência local em produção, tokenização rápida e busca vetorial com zero dependência de Python.
* **`Tier 1 (lite-core)`**: Perfil otimizado do EmbeddingGemma (via MRL + Quantização INT8/INT4/1-bit) voltado para PCs modestos, notebooks sem GPU e Raspberry Pi 4/5 (`50 MB – 250 MB` RAM).
* **`Tier 2 (lite-edge)`**: Modelo estudante (*Student*) menor (`10M – 30M` parâmetros), com vocabulário podado e camadas reduzidas, destilado a partir do EmbeddingGemma para gateways Linux IoT e daemons ultra-leves (`15 MB – 50 MB` RAM).
* **`Tier 3 (lite-mcu)`**: Micro-modelo destilado (`100K – 1M` parâmetros) com arquitetura não-Transformer pesada (ex: 1D-CNN, TinyMLP ou Bag-of-Subword-Hashes) operando em aritmética inteira estática para microcontroladores como ESP32/ESP32-S3 (`< 512 KB` SRAM).

---

## 2. Técnicas de Compressão e Otimização

* **MRL (*Matryoshka Representation Learning* / Truncamento Matryoshka)**:
  Propriedade em que as primeiras $k$ dimensões de um vetor de embedding de tamanho $D$ (onde $k \in \{64, 128, 256\}$ e $k < D$) já contêm a maior parte da informação semântica, permitindo cortar (*slice*) o vetor final e re-normalizá-lo sem re-executar camadas extras.
* **PTQ (*Post-Training Quantization*)**:
  Conversão dos pesos do modelo (e opcionalmente ativações) de ponto flutuante (`FP32`/`BF16`) para inteiros de menor precisão (`INT8` ou `INT4`) após o treinamento, usando ou não um dataset de calibração.
  * *Dynamic Quantization*: Pesos em `INT8`, ativações quantizadas dinamicamente em tempo de execução.
  * *Static Quantization*: Pesos e ativações em `INT8` usando fatores de escala (`scale`) e `zero_point` pré-calculados em `data/calibration/`. Obrigatório para o Tier 3.
* **QAT (*Quantization-Aware Training*)**:
  Ajuste fino (*fine-tuning*) curto simulando o ruído de arredondamento da quantização durante o *forward pass* para recuperar perdas de qualidade em compressões agressivas (`INT4` ou modelos muito pequenos).
* **Binary Quantization (`1-bit` / Bitpacking)**:
  Transformação do vetor de saída contínuo $v \in \mathbb{R}^d$ em um vetor binário $b \in \{0, 1\}^d$ aplicando limiar no zero ($b_i = 1 \text{ se } v_i > 0 \text{ senão } 0$) e empacotando os bits em inteiros sem sinal (`uint64_t` ou `uint32_t`). Reduz o tamanho do embedding em 32x comparado ao `FP32`.
* **Structured Pruning (Poda Estruturada)**:
  Remoção física de estruturas inteiras da rede neural (camadas Transformer inteiras, cabeças de atenção ou redução de `intermediate_size`), diminuindo de fato as matrizes e acelerando CPU comum — ao contrário de *unstructured pruning* (zerar pesos esparsos), que CPUs comuns raramente aceleram bem.
* **Knowledge Distillation (Destilação Professor-Aluno)**:
  Processo onde o EmbeddingGemma original (*Teacher*, congelado) gera vetores densos e matrizes de similaridade para um corpus, e um modelo muito menor (*Student*) é treinado para imitar a geometria do espaço vetorial do professor.
* **Vocabulary Pruning (Poda de Vocabulário)**:
  Construção de um subconjunto reduzido do tokenizador original mantendo apenas os $N$ tokens mais frequentes nos domínios-alvo (PT-BR, EN, código/CLI/IoT) e remapeando as linhas correspondentes da camada de embedding de entrada.
* **Subword / Character N-gram Hashing**:
  Técnica para o Tier 3 (ESP32) que elimina completamente a necessidade de armazenar um dicionário de strings na memória Flash/RAM: divide a palavra em trigramas/tetragramas de caracteres (ex: `"<lu"`, `"luz"`, `"uz>"`) e aplica uma função hash rápida (`FNV-1a` ou `MurmurHash3`) módulo $B$ (*buckets*) para indexar diretamente uma tabela compacta.

---

## 3. Operações Matemáticas e Convenções no Código

* **Pooling Strategy (`pooling_mode`)**:
  Método usado para colapsar a sequência de estados ocultos dos tokens $(L \times D)$ em um único vetor $(1 \times D)$ (ex: `mean_pooling` mascarado pela `attention_mask`). **Regra crítica:** O `runtime/` deve replicar bit-a-bit a mesma estratégia de *pooling* e máscara usada pelo modelo base no `lab/`.
* **L2 Normalization (`l2_norm`)**:
  Operação obrigatória após qualquer truncamento MRL:
  $$\hat{v} = \frac{v}{\max(\|v\|_2, \epsilon)}$$
  onde $\epsilon = 10^{-12}$ evita divisão por zero.
* **Cosine Similarity**:
  Para vetores já normalizados em L2, equivale simplesmente ao produto escalar (*dot product*):
  $$\text{sim}(u, v) = \sum_{i=1}^{d} u_i v_i$$
* **Hamming Distance**:
  Número de posições de bits diferentes entre dois vetores binarizados $a$ e $b$. Calculada em hardware via `POPCNT(a XOR b)`. Quanto **menor** a distância de Hamming, **maior** a similaridade semântica.
* **Arena Buffer (`arena_buf`)**:
  Bloco contíguo de memória estática pré-alocado na inicialização do Tier 3 (ESP32) onde todas as ativações intermediárias das camadas são escritas e reutilizadas, garantindo **zero chamadas a `malloc`/`free`** durante a inferência.

---

## 4. Métricas de Qualidade e Performance

* **`Recall@K` (`R@1`, `R@5`, `R@10`)**: Proporção de consultas em que o documento/intenção correto aparece entre os $K$ primeiros resultados recuperados. Métrica primária para RAG local e roteamento de comandos IoT.
* **`NDCG@10` (*Normalized Discounted Cumulative Gain*)**: Avalia não apenas se os itens relevantes apareceram no Top 10, mas se os mais relevantes ficaram nas primeiras posições.
* **`Spearman Rank Correlation` ($\rho$)**: Mede o quão bem a ordem de similaridade entre pares de frases se preserva em tarefas de STS (*Semantic Textual Similarity*).
* **`Parity Drift` ($\Delta_{\max}$ / Cosine Parity)**: Similaridade de cosseno média entre o embedding gerado pelo modelo original em PyTorch e o embedding gerado pelo artefato exportado no Runtime (`ONNX`/`Rust`/`C`) para a mesma string de entrada. Deve ser $\ge 0.999$ para exportação sem perda e documentada para quantizados.
* **`Cold-Start Latency` ($T_{\text{cold}}$)**: Tempo total desde a invocação do processo no SO até o primeiro vetor ser retornado (inclui *mmap*/carregamento de pesos + tokenização + 1ª inferência). Vital para casos de uso de CLI/scripting.
* **`Warm Latency` ($T_{\text{p50}}, T_{\text{p95}}$)**: Latência por texto com o modelo já carregado em memória, medida no percentil 50 (mediana) e percentil 95, sempre com `batch_size = 1` para refletir uso interativo real em borda.
* **`Peak RSS` (*Resident Set Size*)**: Pico real de memória física ocupada pelo processo no sistema operacional durante a carga e inferência (medido externamente ao código Python/Rust via `ru_maxrss` / `/proc/pid/status` / `cgroups`).