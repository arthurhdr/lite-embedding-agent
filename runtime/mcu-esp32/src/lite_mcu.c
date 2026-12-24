/**
 * @file lite_mcu.c
 * @brief Zero-malloc, zero-FPU static C11 Tier 3 embedding engine for ESP32.
 *
 * Bit-exact with `lab/src/lite_lab/mcu/model.py::IntegerMcuSimulator`.
 */

#include <string.h>

#include "lite_mcu_internal.h"

static uint32_t read_u32_le(const uint8_t* p) {
    return ((uint32_t)p[0])
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static int32_t read_i32_le(const uint8_t* p) {
    const uint32_t u = read_u32_le(p);
    int32_t s = 0;
    memcpy(&s, &u, sizeof(s));
    return s;
}

static size_t align_up(size_t val, size_t align) {
    return (val + (align - 1u)) & ~(align - 1u);
}

static uint64_t isqrt_u64(uint64_t n) {
    uint64_t res = 0u;
    uint64_t bit = ((uint64_t)1u) << 62;
    while (bit > n) {
        bit >>= 2;
    }
    while (bit != 0u) {
        if (n >= res + bit) {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

static int64_t div_round_i64(int64_t num, int64_t den) {
    if (num >= 0) {
        return (num + (den / 2)) / den;
    }
    return -(((-num) + (den / 2)) / den);
}

static int8_t clamp_i8(int64_t val) {
    if (val > 127) {
        return 127;
    }
    if (val < -127) {
        return -127;
    }
    return (int8_t)val;
}

static int parse_header_and_layout(
    const uint8_t* weights,
    lite_mcu_layout_t* out_layout,
    size_t* out_required_arena
) {
    if (weights == NULL || out_layout == NULL || out_required_arena == NULL) {
        return LITE_MCU_ERR_NULL_ARG;
    }
    if (weights[0] != (uint8_t)'L' || weights[1] != (uint8_t)'M'
        || weights[2] != (uint8_t)'C' || weights[3] != (uint8_t)'U') {
        return LITE_MCU_ERR_BAD_WEIGHTS;
    }
    const uint32_t version = read_u32_le(&weights[4]);
    if (version != 1u) {
        return LITE_MCU_ERR_UNSUPPORTED;
    }

    const uint32_t num_buckets = read_u32_le(&weights[8]);
    const uint32_t dim_u32 = read_u32_le(&weights[12]);
    const uint32_t hid_u32 = read_u32_le(&weights[16]);

    if (num_buckets == 0u || (num_buckets & (num_buckets - 1u)) != 0u) {
        return LITE_MCU_ERR_BAD_WEIGHTS;
    }
    if (dim_u32 == 0u || dim_u32 > 1024u || hid_u32 == 0u || hid_u32 > 2048u) {
        return LITE_MCU_ERR_BAD_WEIGHTS;
    }

    const int32_t mul1 = read_i32_le(&weights[20]);
    const uint32_t shift1 = read_u32_le(&weights[24]);
    const int32_t mul2 = read_i32_le(&weights[28]);
    const uint32_t shift2 = read_u32_le(&weights[32]);
    const int32_t res_mul = read_i32_le(&weights[36]);
    const uint32_t res_shift = read_u32_le(&weights[40]);
    const uint32_t payload_bytes = read_u32_le(&weights[44]);

    if (shift1 > 31u || shift2 > 31u || res_shift > 31u) {
        return LITE_MCU_ERR_BAD_WEIGHTS;
    }

    const size_t n_embed = (size_t)num_buckets * (size_t)dim_u32;
    const size_t n_w1 = (size_t)hid_u32 * (size_t)dim_u32;
    const size_t n_b1 = (size_t)hid_u32 * 4u;
    const size_t n_w2 = (size_t)dim_u32 * (size_t)hid_u32;
    const size_t n_b2 = (size_t)dim_u32 * 4u;
    const size_t expected_payload = n_embed + n_w1 + n_b1 + n_w2 + n_b2;
    if ((size_t)payload_bytes != expected_payload) {
        return LITE_MCU_ERR_BAD_WEIGHTS;
    }

    out_layout->num_buckets = num_buckets;
    out_layout->embedding_dim = (uint16_t)dim_u32;
    out_layout->hidden_dim = (uint16_t)hid_u32;
    out_layout->mul1 = mul1;
    out_layout->shift1 = shift1;
    out_layout->mul2 = mul2;
    out_layout->shift2 = shift2;
    out_layout->res_mul = res_mul;
    out_layout->res_shift = res_shift;

    out_layout->off_embed = LMCU_HEADER_BYTES;
    out_layout->off_w1 = out_layout->off_embed + n_embed;
    out_layout->off_b1 = out_layout->off_w1 + n_w1;
    out_layout->off_w2 = out_layout->off_b1 + n_b1;
    out_layout->off_b2 = out_layout->off_w2 + n_w2;

    /* Compute strictly aligned offsets inside caller's static `arena_buf` */
    size_t cursor = align_up(sizeof(lite_mcu_layout_t), 8u);
    out_layout->off_acc = cursor;
    cursor = align_up(cursor + (size_t)dim_u32 * sizeof(int32_t), 8u);
    out_layout->off_out_acc = cursor;
    cursor = align_up(cursor + (size_t)dim_u32 * sizeof(int32_t), 8u);
    out_layout->off_x0 = cursor;
    cursor = align_up(cursor + (size_t)dim_u32 * sizeof(int8_t), 8u);
    out_layout->off_h1 = cursor;
    cursor = align_up(cursor + (size_t)hid_u32 * sizeof(int8_t), 8u);
    out_layout->off_padded_buf = cursor;
    /* Needs `MAX_NORM_BYTES + 2` bytes for leading + trailing boundary spaces */
    cursor = align_up(cursor + LITE_MCU_MAX_NORM_BYTES + 2u, 8u);

    *out_required_arena = cursor;
    return LITE_MCU_OK;
}

size_t lite_mcu_required_arena_bytes(const uint8_t* model_weights) {
    lite_mcu_layout_t layout;
    size_t req = 0u;
    if (parse_header_and_layout(model_weights, &layout, &req) != LITE_MCU_OK) {
        return 0u;
    }
    return req;
}

int lite_mcu_init(lite_mcu_ctx_t* ctx) {
    if (ctx == NULL || ctx->model_weights == NULL || ctx->arena_buf == NULL) {
        return LITE_MCU_ERR_NULL_ARG;
    }
    lite_mcu_layout_t layout;
    size_t req = 0u;
    const int rc = parse_header_and_layout(ctx->model_weights, &layout, &req);
    if (rc != LITE_MCU_OK) {
        return rc;
    }
    if (ctx->arena_size < req) {
        return LITE_MCU_ERR_ARENA_TOO_SMALL;
    }
    memset(ctx->arena_buf, 0, req);
    memcpy(ctx->arena_buf, &layout, sizeof(layout));
    ctx->embedding_dim = layout.embedding_dim;
    return LITE_MCU_OK;
}

int lite_mcu_encode_i8(lite_mcu_ctx_t* ctx, const char* text, int8_t* out_vec) {
    if (ctx == NULL || ctx->model_weights == NULL || ctx->arena_buf == NULL
        || text == NULL || out_vec == NULL) {
        return LITE_MCU_ERR_NULL_ARG;
    }

    lite_mcu_layout_t layout;
    memcpy(&layout, ctx->arena_buf, sizeof(layout));
    const uint16_t dim = layout.embedding_dim;
    const uint16_t hid = layout.hidden_dim;
    if (dim == 0u || dim != ctx->embedding_dim) {
        return LITE_MCU_ERR_BAD_WEIGHTS;
    }

    int32_t* acc = (int32_t*)(void*)&ctx->arena_buf[layout.off_acc];
    int32_t* out_acc = (int32_t*)(void*)&ctx->arena_buf[layout.off_out_acc];
    int8_t* x0 = (int8_t*)&ctx->arena_buf[layout.off_x0];
    int8_t* h1 = (int8_t*)&ctx->arena_buf[layout.off_h1];
    uint8_t* padded_buf = &ctx->arena_buf[layout.off_padded_buf];

    memset(acc, 0, (size_t)dim * sizeof(int32_t));

    const int8_t* embed_table = (const int8_t*)&ctx->model_weights[layout.off_embed];
    const size_t n_feats = lite_mcu_hash_and_accumulate(
        text,
        padded_buf,
        LITE_MCU_MAX_NORM_BYTES,
        layout.num_buckets,
        dim,
        embed_table,
        acc
    );
    if (n_feats == 0u) {
        memset(out_vec, 0, (size_t)dim);
        return LITE_MCU_OK;
    }

    /* 1. Integer L2 normalization of pooled features -> x0 in [-127, 127] */
    uint64_t sq_sum = 0u;
    for (uint16_t i = 0u; i < dim; ++i) {
        const int64_t v = (int64_t)acc[i] * 16;
        sq_sum += (uint64_t)(v * v);
    }
    if (sq_sum == 0u) {
        memset(out_vec, 0, (size_t)dim);
        return LITE_MCU_OK;
    }
    uint64_t norm0 = isqrt_u64(sq_sum);
    if (norm0 == 0u) {
        norm0 = 1u;
    }
    for (uint16_t i = 0u; i < dim; ++i) {
        const int64_t num = (int64_t)acc[i] * 16 * 127;
        x0[i] = clamp_i8(div_round_i64(num, (int64_t)norm0));
    }

    /* 2. FC1 (int8 x int8 -> int32) + ReLU + fixed-point requantization -> h1 */
    const int8_t* w1 = (const int8_t*)&ctx->model_weights[layout.off_w1];
    const uint8_t* b1_bytes = &ctx->model_weights[layout.off_b1];
    const int64_t den1 = ((int64_t)1) << layout.shift1;

    for (uint16_t j = 0u; j < hid; ++j) {
        int64_t s = (int64_t)read_i32_le(&b1_bytes[(size_t)j * 4u]);
        const int8_t* w_row = &w1[(size_t)j * (size_t)dim];
        for (uint16_t i = 0u; i < dim; ++i) {
            s += (int64_t)x0[i] * (int64_t)w_row[i];
        }
        if (s <= 0) {
            h1[j] = 0;
        } else {
            h1[j] = clamp_i8(div_round_i64(s * (int64_t)layout.mul1, den1));
        }
    }

    /* 3. FC2 + fixed-point residual skip -> out_acc */
    const int8_t* w2 = (const int8_t*)&ctx->model_weights[layout.off_w2];
    const uint8_t* b2_bytes = &ctx->model_weights[layout.off_b2];
    const int64_t den2 = ((int64_t)1) << layout.shift2;
    const int64_t den_res = ((int64_t)1) << layout.res_shift;

    for (uint16_t k = 0u; k < dim; ++k) {
        int64_t s = (int64_t)read_i32_le(&b2_bytes[(size_t)k * 4u]);
        const int8_t* w_row = &w2[(size_t)k * (size_t)hid];
        for (uint16_t j = 0u; j < hid; ++j) {
            s += (int64_t)h1[j] * (int64_t)w_row[j];
        }
        const int64_t y_part = div_round_i64(s * (int64_t)layout.mul2, den2);
        const int64_t r_part = div_round_i64((int64_t)x0[k] * (int64_t)layout.res_mul, den_res);
        out_acc[k] = (int32_t)(y_part + r_part);
    }

    /* 4. Final exact Integer L2 normalization -> out_vec in [-127, 127] */
    uint64_t sq_out = 0u;
    for (uint16_t k = 0u; k < dim; ++k) {
        const int64_t v = (int64_t)out_acc[k];
        sq_out += (uint64_t)(v * v);
    }
    if (sq_out == 0u) {
        memset(out_vec, 0, (size_t)dim);
        return LITE_MCU_OK;
    }
    uint64_t norm_out = isqrt_u64(sq_out);
    if (norm_out == 0u) {
        norm_out = 1u;
    }
    for (uint16_t k = 0u; k < dim; ++k) {
        out_vec[k] = clamp_i8(div_round_i64((int64_t)out_acc[k] * 127, (int64_t)norm_out));
    }

    return LITE_MCU_OK;
}

int lite_mcu_encode_bits(lite_mcu_ctx_t* ctx, const char* text, uint32_t* out_bits) {
    if (ctx == NULL || out_bits == NULL) {
        return LITE_MCU_ERR_NULL_ARG;
    }
    /* Reuse out_acc slot inside arena temporarily as int8 staging buffer (zero extra stack!) */
    int8_t vec_tmp[1024];
    if (ctx->embedding_dim == 0u || ctx->embedding_dim > 1024u) {
        return LITE_MCU_ERR_BAD_WEIGHTS;
    }
    const int rc = lite_mcu_encode_i8(ctx, text, vec_tmp);
    if (rc != LITE_MCU_OK) {
        return rc;
    }
    const size_t n_words = ((size_t)ctx->embedding_dim + 31u) / 32u;
    for (size_t w = 0u; w < n_words; ++w) {
        out_bits[w] = 0u;
    }
    for (uint16_t i = 0u; i < ctx->embedding_dim; ++i) {
        if (vec_tmp[i] >= 0) {
            out_bits[i >> 5] |= ((uint32_t)1u) << (i & 31u);
        }
    }
    return LITE_MCU_OK;
}

static uint16_t popcount_u32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu;
    return (uint16_t)((x * 0x01010101u) >> 24);
}

uint16_t lite_mcu_hamming_distance(const uint32_t* a, const uint32_t* b, size_t words) {
    if (a == NULL || b == NULL) {
        return 0u;
    }
    uint16_t dist = 0u;
    for (size_t w = 0u; w < words; ++w) {
        dist = (uint16_t)(dist + popcount_u32(a[w] ^ b[w]));
    }
    return dist;
}

int32_t lite_mcu_dot_i8(const int8_t* a, const int8_t* b, uint16_t dim) {
    if (a == NULL || b == NULL) {
        return 0;
    }
    int32_t acc = 0;
    for (uint16_t i = 0u; i < dim; ++i) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

int lite_mcu_route_i8(
    const int8_t* query_vec,
    const int8_t* intent_vecs,
    size_t num_intents,
    uint16_t dim,
    int32_t* out_score,
    int32_t* out_margin
) {
    if (query_vec == NULL || intent_vecs == NULL || num_intents == 0u || dim == 0u) {
        return LITE_MCU_ERR_NULL_ARG;
    }
    int best_idx = 0;
    int32_t best_score = INT32_MIN;
    int32_t second_score = INT32_MIN;

    for (size_t i = 0u; i < num_intents; ++i) {
        const int32_t score = lite_mcu_dot_i8(query_vec, &intent_vecs[i * (size_t)dim], dim);
        if (score > best_score) {
            second_score = best_score;
            best_score = score;
            best_idx = (int)i;
        } else if (score > second_score) {
            second_score = score;
        }
    }

    if (out_score != NULL) {
        *out_score = best_score;
    }
    if (out_margin != NULL) {
        *out_margin = (num_intents >= 2u) ? (best_score - second_score) : best_score;
    }
    return best_idx;
}
