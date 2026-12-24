CC ?= gcc
CFLAGS_STRICT := -std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Iinclude -Isrc
SANITIZERS := -fsanitize=address,undefined -fno-omit-frame-pointer

SRCS := src/lite_mcu.c src/lite_mcu_tok.c
TEST_SRC := tests/test_host.c

WEIGHTS_BIN ?= ../../artifacts/models/tier3_mcu_esp32/lite_mcu_weights.bin
GOLDEN_BIN  ?= ../../artifacts/models/tier3_mcu_esp32/parity_golden_100.bin

.PHONY: all test test-san test-clang bench clean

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

clean:
	rm -rf build
