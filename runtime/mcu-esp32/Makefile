CC ?= gcc
CFLAGS_STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Iinclude -Isrc
SANITIZERS := -fsanitize=address,undefined -fno-omit-frame-pointer

SRCS := src/lite_mcu.c src/lite_mcu_tok.c
TEST_SRC := tests/test_host.c

WEIGHTS_BIN ?= ../../artifacts/models/tier3_mcu_esp32/lite_mcu_weights.bin
GOLDEN_BIN  ?= ../../artifacts/models/tier3_mcu_esp32/parity_golden_100.bin

.PHONY: all test test-san test-clang test-ci check-symbols bench clean

all: build/test_host_release

build:
	mkdir -p build

build/test_host_san: $(SRCS) $(TEST_SRC) include/lite_mcu.h src/lite_mcu_internal.h | build
	$(CC) $(CFLAGS_STRICT) -O1 -g $(SANITIZERS) $(SRCS) $(TEST_SRC) -o $@

build/test_host_release: $(SRCS) $(TEST_SRC) include/lite_mcu.h src/lite_mcu_internal.h | build
	$(CC) $(CFLAGS_STRICT) -O3 $(SRCS) $(TEST_SRC) -o $@

test: test-san

test-san: build/test_host_san
	./build/test_host_san $(WEIGHTS_BIN) $(GOLDEN_BIN)

test-clang: | build
	clang $(CFLAGS_STRICT) -O1 -g $(SANITIZERS) $(SRCS) $(TEST_SRC) -o build/test_host_clang
	./build/test_host_clang $(WEIGHTS_BIN) $(GOLDEN_BIN)

bench: build/test_host_release
	./build/test_host_release $(WEIGHTS_BIN) $(GOLDEN_BIN)

check-symbols: | build
	$(CC) $(CFLAGS_STRICT) -O2 -c src/lite_mcu.c -o build/lite_mcu.o
	$(CC) $(CFLAGS_STRICT) -O2 -c src/lite_mcu_tok.c -o build/lite_mcu_tok.o
	@if nm -u build/lite_mcu.o build/lite_mcu_tok.o | grep -Eq '\b(malloc|calloc|realloc|free|sqrt|sqrtf|expf|logf)\b'; then \
		echo "ERROR: forbidden heap or FPU symbol found in static MCU runtime!" >&2; \
		nm -u build/lite_mcu.o build/lite_mcu_tok.o >&2; \
		exit 1; \
	fi
	@echo "[mcu-esp32] Symbol audit PASSED: zero malloc/free/libm in lite_mcu.o & lite_mcu_tok.o"

test-ci: check-symbols build/test_host_san
	cd ../../lab && uv run python -m lite_lab.mcu.gen_ci_fixture --out-dir ../runtime/mcu-esp32/build/ci_fixture
	./build/test_host_san build/ci_fixture/lite_mcu_weights.bin build/ci_fixture/parity_golden_100.bin
	clang $(CFLAGS_STRICT) -O1 -g $(SANITIZERS) $(SRCS) $(TEST_SRC) -o build/test_host_clang
	./build/test_host_clang build/ci_fixture/lite_mcu_weights.bin build/ci_fixture/parity_golden_100.bin

clean:
	rm -rf build
