# CONTEXT.md — Contexto, Filosofia e Visão de Produto

## 1. O Problema Real
A maior parte das aplicações modernas de IA depende de APIs em nuvem ou de modelos locais pesados que exigem GPUs dedicadas, gigabytes de RAM e stacks complexas em Python. Isso cria quatro barreiras críticas para sistemas do mundo real:

1. **Exclusão de Hardware Modesto e Embarcado:** Dispositivos como Raspberry Pi, mini-PCs antigos, roteadores inteligentes e microcontroladores (ESP32) ficam incapazes de processar semântica localmente, sendo reduzidos a meros clientes HTTP dependentes de internet.
2. **Falta de Privacidade e Soberania:** Assistentes pessoais em PCs, indexadores de documentos privados, logs de sistema e automações residenciais (Smart Home/IoT) frequentemente não podem enviar dados sensíveis para servidores externos.
3. **Latência de Rede e Fragilidade Offline:** Um dispositivo de IoT autônomo ou um script de linha de comando (`CLI`) que resolve problemas na hora não pode depender de conexão estável ou esperar `300ms–1500ms` de *round-trip* de rede para entender uma intenção ou buscar contexto.
4. **Desperdício Computacional:** Em computadores pessoais, manter um serviço de embeddings consumindo `1.5 GB` de RAM em segundo plano apenas para busca local, *routing* de comandos ou memória de um assistente é inaceitável.

---

## 2. A Visão do `lite-embedding-agent`
Construir uma família aberta, auditável e extremamente enxuta de modelos de embeddings e motores de inferência derivada do **EmbeddingGemma**, capaz de entregar inteligência semântica útil com **o menor consumo possível de RAM, CPU, energia e armazenamento**.

O lema de engenharia do projeto é:
> **"Privado por padrão, instantâneo na CPU, zero Python em produção e mensurável a cada byte economizado."**

---

## 3. Casos de Uso Alvo (Norteadores de Design)

Toda decisão técnica (tamanho de contexto, vocabulário, dimensionalidade e latência) deve servir diretamente a estes quatro cenários práticos:

### 3.1. Internet of Things (IoT) Autônomo & Smart Things
* **Cenário:** Sensores inteligentes, hubs residenciais offline (Raspberry Pi / ESP32-S3) que interpretam comandos naturais locais (*"apagar luzes do escritório"*, *"modo dormir"*, *"verificar consumo anormal na cozinha"*) sem nuvem.
* **Requisito:** Textos curtos (`8 a 64 tokens`), resposta em poucos milissegundos, baixíssimo uso de SRAM/Flash, operação 24/7 sem vazamento de memória (*memory leaks*).

### 3.2. Scripting "On-the-Fly" e Ferramentas CLI Unix
* **Cenário:** Um desenvolvedor ou administrador de sistemas usa o binário no terminal (ex: `journalctl -n 500 | lite-embed match "falha crítica de permissão de disco"`) para filtrar logs, encontrar comandos, rotear scripts shell ou classificar saídas em tempo real.
* **Requisito:** **Cold-start quase instantâneo (`< 50 ms`)**. Se o programa demorar 3 segundos para carregar bibliotecas pesadas (como acontece em Python/PyTorch), ele é inútil para scripting de terminal.

### 3.3. Assistentes Pessoais Locais em Computadores Modestos
* **Cenário:** Um daemon leve rodando silenciosamente em segundo plano em um notebook sem GPU dedicada, indexando notas pessoais, histórico de código, arquivos locais e servindo de memória semântica (RAG local) e *tool router* (decidindo qual função/script chamar com base no pedido do usuário).
* **Requisito:** Consumo de RAM residente mínimo (`< 100 MB` no Tier 1, `< 35 MB` no Tier 2), suporte sólido a **Português (PT-BR)** e **Inglês (EN)**, além de termos técnicos de programação/sistemas.

### 3.4. Roteamento de Agentes Locais (*Semantic Tool Routing*)
* **Cenário:** Antes de acionar um LLM local pesado (ou mesmo evitando acioná-lo), um embedding ultra-leve decide em `2 ms` se a entrada do usuário mapeia diretamente para uma ação determinística conhecida, economizando 95% de bateria e CPU.

---

## 4. Por que um Repositório "From Scratch" e não um Fork de Repositório Gigante?
Decidiu-se **não** fazer fork do código-fonte completo do `transformers` ou do repositório monolítico do Gemma pelos seguintes motivos:
* **Clareza Arquitetural:** Fazer fork de centenas de milhares de linhas de código esconde o valor real da engenharia de compressão e cria dívida de manutenção constante.
* **Foco nos Pesos e no Runtime:** O ativo derivado são os **pesos otimizados/destilados** do EmbeddingGemma e o **motor de inferência enxuto**. O código de laboratório consome os pesos oficiais limpos, aplica transformações matemáticas controladas e exporta artefatos independentes.
* **Conformidade Legal e Transparência:** Mantém rastreabilidade limpa da licença do modelo base (Apache 2.0 no EmbeddingGemma 2 / Gemma Terms aplicáveis) e separa claramente o código autoral do projeto dos pesos derivados.

---

## 5. Restrições Não-Negociáveis (Princípios de Design)
1. **Proibido Otimizar às Cegas:** Nenhuma técnica de compressão entra na branch principal se não passar pelo `BENCHMARK.md` provando sua relação *Memória × Latência × Qualidade*.
2. **Bilinguismo Essencial (PT-BR + EN):** Qualquer poda de vocabulário ou destilação deve preservar desempenho tanto em português quanto em inglês e jargão técnico/CLI.
3. **Filosofia de Camadas (Tiers), não "Bala de Prata":** Respeitar os limites da física. Não tentar enfiar um Transformer bruto em 520 KB de SRAM; usar destilação e arquiteturas apropriadas para cada Tier.
4. **Conformidade com Termos de Uso (ToS):** Todo o código é desenvolvido de forma limpa; eventuais datasets de destilação devem vir de corpora abertos permissivos (Apache/MIT/CC-BY) ou pares curados próprios, sem violar termos de APIs de terceiros.