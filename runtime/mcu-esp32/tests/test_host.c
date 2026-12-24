/**
 * @file test_host.c
 * @brief Host C11 test suite, adversarial edge-case tester, and 100-probe bit-exact
 *        parity auditor (`Max Abs Diff == 0`) for Tier 3 (`lite-mcu`).
 *
 * Build with `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -fsanitize=address,undefined`.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "lite_mcu.h"

static uint32_t rd_u32_le(const uint8_t* p) {
    return ((uint32_t)p[0])
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static uint8_t* read_entire_file(const char* path, size_t* out_size) {
    FILE* f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    const size_t nread = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (nread != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *out_size = (size_t)sz;
    return buf;
}

static int test_error_handling_and_edge_cases(const uint8_t* weights) {
    static uint8_t tiny_arena[32];
    static uint8_t static_arena[LITE_MCU_DEFAULT_ARENA_BYTES];
    int8_t vec[128];
    uint32_t bits[4];

    /* 1. Null safety */
    if (lite_mcu_init(NULL) != LITE_MCU_ERR_NULL_ARG) {
        fprintf(stderr, "FAIL: init(NULL) did not return ERR_NULL_ARG\n");
        return 1;
    }

    /* 2. Bad magic rejection */
    uint8_t bad_hdr[64];
    memset(bad_hdr, 0, sizeof(bad_hdr));
    lite_mcu_ctx_t bad_ctx = { bad_hdr, static_arena, sizeof(static_arena), 0u };
    if (lite_mcu_init(&bad_ctx) != LITE_MCU_ERR_BAD_WEIGHTS) {
        fprintf(stderr, "FAIL: bad magic not rejected\n");
        return 1;
    }

    /* 3. Too-small arena rejection */
    lite_mcu_ctx_t small_ctx = { weights, tiny_arena, sizeof(tiny_arena), 0u };
    if (lite_mcu_init(&small_ctx) != LITE_MCU_ERR_ARENA_TOO_SMALL) {
        fprintf(stderr, "FAIL: tiny arena not rejected\n");
        return 1;
    }

    /* 4. Valid init & zero-division safety on empty/whitespace strings */
    const size_t req_arena = lite_mcu_required_arena_bytes(weights);
    if (req_arena == 0u || req_arena > sizeof(static_arena)) {
        fprintf(stderr, "FAIL: unexpected required arena=%zu\n", req_arena);
        return 1;
    }

    lite_mcu_ctx_t ctx = { weights, static_arena, sizeof(static_arena), 0u };
    if (lite_mcu_init(&ctx) != LITE_MCU_OK) {
        fprintf(stderr, "FAIL: valid init failed\n");
        return 1;
    }

    const char* empties[] = { "", " ", "   \t\n  ", "!!!???..." };
    for (size_t e = 0u; e < sizeof(empties) / sizeof(empties[0]); ++e) {
        memset(vec, 42, sizeof(vec));
        if (lite_mcu_encode_i8(&ctx, empties[e], vec) != LITE_MCU_OK) {
            fprintf(stderr, "FAIL: encode_i8 failed on empty probe %zu\n", e);
            return 1;
        }
        for (uint16_t d = 0u; d < ctx.embedding_dim; ++d) {
            if (vec[d] != 0) {
                fprintf(stderr, "FAIL: expected zero vector for empty probe %zu\n", e);
                return 1;
            }
        }
    }

    /* 5. Hamming distance & intent routing sanity */
    uint32_t a[2] = { 0xAAAAAAAAu, 0x0000FFFFu };
    uint32_t b[2] = { 0x55555555u, 0x00000000u };
    if (lite_mcu_hamming_distance(a, b, 2u) != 48u) {
        fprintf(stderr, "FAIL: hamming distance mismatch\n");
        return 1;
    }

    if (lite_mcu_encode_bits(&ctx, "apagar as luzes do escritorio", bits) != LITE_MCU_OK) {
        fprintf(stderr, "FAIL: encode_bits failed\n");
        return 1;
    }

    int8_t intents[2 * 64];
    int8_t query[64];
    if (ctx.embedding_dim == 64u) {
        if (lite_mcu_encode_i8(&ctx, "apagar as luzes do escritorio", &intents[0]) != 0
            || lite_mcu_encode_i8(&ctx, "trancar a fechadura da porta", &intents[64]) != 0
            || lite_mcu_encode_i8(&ctx, "apagar as luzes do escritorio", query) != 0) {
            fprintf(stderr, "FAIL: routing encode failed\n");
            return 1;
        }
        int32_t score = 0;
        int32_t margin = 0;
        const int best = lite_mcu_route_i8(query, intents, 2u, 64u, &score, &margin);
        if (best != 0 || score <= 0 || margin <= 0) {
            fprintf(
                stderr,
                "FAIL: expected self-match intent 0, got %d (score=%d, margin=%d)\n",
                best,
                score,
                margin
            );
            return 1;
        }
    }

    printf(
        "[test_host] Unit & edge-case checks PASSED (required_arena=%zu bytes, dim=%u)\n",
        req_arena,
        (unsigned)ctx.embedding_dim
    );
    return 0;
}

static int audit_golden_parity_and_bench(
    const uint8_t* weights,
    const uint8_t* golden,
    size_t golden_size
) {
    static uint8_t static_arena[LITE_MCU_DEFAULT_ARENA_BYTES];
    lite_mcu_ctx_t ctx = { weights, static_arena, sizeof(static_arena), 0u };
    if (lite_mcu_init(&ctx) != LITE_MCU_OK) {
        fprintf(stderr, "FAIL: init failed in parity audit\n");
        return 1;
    }

    if (golden_size < 16u || memcmp(golden, "LGOL", 4u) != 0) {
        fprintf(stderr, "FAIL: invalid golden parity file header\n");
        return 1;
    }

    const uint32_t num_probes = rd_u32_le(&golden[4]);
    const uint32_t dim = rd_u32_le(&golden[8]);
    const uint32_t bit_words = rd_u32_le(&golden[12]);

    if (dim != (uint32_t)ctx.embedding_dim || dim > 1024u || bit_words > 32u) {
        fprintf(stderr, "FAIL: golden dim=%u mismatch with ctx dim=%u\n", dim, (unsigned)ctx.embedding_dim);
        return 1;
    }

    size_t off = 16u;
    int max_abs_diff = 0;
    uint32_t bit_mismatches = 0u;
    char text_buf[4096];
    int8_t got_i8[1024];
    uint32_t got_bits[32];

    for (uint32_t p = 0u; p < num_probes; ++p) {
        if (off + 4u > golden_size) {
            fprintf(stderr, "FAIL: truncated golden file at probe %u\n", p);
            return 1;
        }
        const uint32_t tlen = rd_u32_le(&golden[off]);
        off += 4u;
        if (tlen >= sizeof(text_buf) || off + tlen + dim + (bit_words * 4u) > golden_size) {
            fprintf(stderr, "FAIL: probe %u length %u out of bounds\n", p, tlen);
            return 1;
        }
        memcpy(text_buf, &golden[off], tlen);
        text_buf[tlen] = '\0';
        off += tlen;

        const int8_t* exp_i8 = (const int8_t*)&golden[off];
        off += dim;

        uint32_t exp_bits[32];
        for (uint32_t w = 0u; w < bit_words; ++w) {
            exp_bits[w] = rd_u32_le(&golden[off]);
            off += 4u;
        }

        if (lite_mcu_encode_i8(&ctx, text_buf, got_i8) != LITE_MCU_OK) {
            fprintf(stderr, "FAIL: encode_i8 error at probe %u\n", p);
            return 1;
        }
        if (lite_mcu_encode_bits(&ctx, text_buf, got_bits) != LITE_MCU_OK) {
            fprintf(stderr, "FAIL: encode_bits error at probe %u\n", p);
            return 1;
        }

        for (uint32_t d = 0u; d < dim; ++d) {
            int diff = (int)got_i8[d] - (int)exp_i8[d];
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > max_abs_diff) {
                max_abs_diff = diff;
                fprintf(
                    stderr,
                    "MISMATCH probe=%u dim=%u got=%d exp=%d text='%.40s'\n",
                    p, d, (int)got_i8[d], (int)exp_i8[d], text_buf
                );
            }
        }
        for (uint32_t w = 0u; w < bit_words; ++w) {
            if (got_bits[w] != exp_bits[w]) {
                bit_mismatches += 1u;
            }
        }
    }

    if (max_abs_diff != 0 || bit_mismatches != 0u) {
        fprintf(
            stderr,
            "FAIL: Parity audit failed! max_abs_diff=%d bit_word_mismatches=%u\n",
            max_abs_diff,
            bit_mismatches
        );
        return 1;
    }

    /* Micro-benchmark: 10,000 zero-malloc encodings on host CPU */
    const char* bench_cmd = "apagar as luzes do escritorio agora por favor";
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int iters = 10000;
    for (int i = 0; i < iters; ++i) {
        (void)lite_mcu_encode_i8(&ctx, bench_cmd, got_i8);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double elapsed_us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6)
        + ((double)(t1.tv_nsec - t0.tv_nsec) / 1e3);
    const double us_per_infer = elapsed_us / (double)iters;

    printf(
        "{\"probes\":%u,\"dim\":%u,\"max_abs_diff\":%d,\"bit_word_mismatches\":%u,"
        "\"required_arena_bytes\":%zu,\"host_us_per_infer\":%.3f,\"passed\":true}\n",
        num_probes,
        dim,
        max_abs_diff,
        bit_mismatches,
        lite_mcu_required_arena_bytes(weights),
        us_per_infer
    );
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <lite_mcu_weights.bin> <parity_golden_100.bin>\n", argv[0]);
        return 2;
    }
    size_t w_size = 0u;
    size_t g_size = 0u;
    uint8_t* weights = read_entire_file(argv[1], &w_size);
    uint8_t* golden = read_entire_file(argv[2], &g_size);
    if (weights == NULL || golden == NULL) {
        fprintf(stderr, "ERROR: Failed to read weights or golden parity file.\n");
        free(weights);
        free(golden);
        return 1;
    }

    int rc = test_error_handling_and_edge_cases(weights);
    if (rc == 0) {
        rc = audit_golden_parity_and_bench(weights, golden, g_size);
    }

    free(weights);
    free(golden);
    return rc;
}
