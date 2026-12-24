# ESP32 Offline Semantic IoT Router (`lite-mcu`, Tier 3)

Exemplo completo em **ESP-IDF** (C11 puro, zero `malloc`, zero FPU) executando roteamento semântico bilíngue PT-BR/EN de intenções IoT diretamente em um **ESP32 / ESP32-S3 / ESP32-C3**.

## Orçamento de Recursos
- **Flash (`.rodata`):** `~529 KB` (`lite_mcu_weights.h`, cabe com folga em qualquer ESP32 de 4 MB Flash sem PSRAM).
- **SRAM Estática (`arena_buf` + tabela de intenções):** **`< 2.5 KB`** (zero alocação dinâmica de heap).
- **Aritmética:** 100% inteira (`int8_t` / `int32_t` / `uint64_t`), sem uso de FPU.

## Como Gerar os Pesos e Compilar
```bash
# 1. Treinar e exportar lite_mcu_weights.h offline (gera em artifacts/models/tier3_mcu_esp32/)
cd lab
uv run python -m lite_lab.mcu.trainer --config ../configs/tier3_mcu_esp32.yaml

# 2. Compilar e rodar no host com sanitizers (GCC/Clang -Wall -Wextra -Werror)
cd ../runtime/mcu-esp32
make test-san && make test-clang && make bench

# 3. Compilar e gravar no ESP32 / ESP32-S3 via ESP-IDF
cd examples/esp32_iot_router
idf.py set-target esp32s3
idf.py build flash monitor
```
