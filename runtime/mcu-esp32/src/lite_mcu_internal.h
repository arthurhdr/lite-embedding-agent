/**
 * @file lite_mcu_internal.h
 * @brief Internal header shared between `lite_mcu.c` and `lite_mcu_tok.c`.
 */

#ifndef LITE_MCU_INTERNAL_H
#define LITE_MCU_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "lite_mcu.h"

#define LMCU_HEADER_BYTES ((size_t)64u)

typedef struct {
    uint32_t num_buckets;
    uint16_t embedding_dim;
    uint16_t hidden_dim;
    int32_t mul1;
    uint32_t shift1;
    int32_t mul2;
    uint32_t shift2;
    int32_t res_mul;
    uint32_t res_shift;
    size_t off_embed;
    size_t off_w1;
    size_t off_b1;
    size_t off_w2;
    size_t off_b2;
    size_t off_padded_buf;
    size_t off_acc;
    size_t off_x0;
    size_t off_h1;
    size_t off_out_acc;
} lite_mcu_layout_t;

size_t lite_mcu_normalize_utf8(const char* raw_utf8, uint8_t* out_buf, size_t max_len);

size_t lite_mcu_hash_and_accumulate(
    const char* raw_utf8,
    uint8_t* padded_buf,
    size_t max_norm_bytes,
    uint32_t num_buckets,
    uint16_t dim,
    const int8_t* embed_table,
    int32_t* acc
);

#endif /* LITE_MCU_INTERNAL_H */
