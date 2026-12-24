/**
 * @file lite_mcu.h
 * @brief Tier 3 (`lite-mcu`) zero-malloc, zero-FPU static C11 embedding runtime for ESP32.
 *
 * Strictly conforms to `ARCHITECTURE.md` Section 5.3. All temporary working memory
 * resides inside caller-provided `arena_buf` (static BSS/stack); zero dynamic heap
 * allocation occurs anywhere in init or inference.
 */

#ifndef LITE_MCU_H
#define LITE_MCU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Status codes returned by `lite_mcu_*` APIs. */
#define LITE_MCU_OK                  0
#define LITE_MCU_ERR_NULL_ARG       -1
#define LITE_MCU_ERR_BAD_WEIGHTS    -2
#define LITE_MCU_ERR_ARENA_TOO_SMALL -3
#define LITE_MCU_ERR_UNSUPPORTED    -4

/** Recommended static SRAM arena size (bytes) for default 64d / 128h Tier 3 model. */
#define LITE_MCU_DEFAULT_ARENA_BYTES ((size_t)2048u)

/** Maximum normalized UTF-8 buffer size (including NUL terminator). */
#define LITE_MCU_MAX_NORM_BYTES      ((size_t)512u)

/**
 * @brief Immutable runtime context (`ARCHITECTURE.md` Section 5.3 contract).
 *
 * Caller sets `model_weights`, `arena_buf`, and `arena_size` before calling
 * `lite_mcu_init()`. `lite_mcu_init()` validates the binary header and populates
 * `embedding_dim`.
 */
typedef struct {
    const uint8_t* model_weights;
    uint8_t* arena_buf;
    size_t arena_size;
    uint16_t embedding_dim;
} lite_mcu_ctx_t;

/**
 * @brief Validate binary weight header and prepare static arena workspace.
 * @return LITE_MCU_OK on success, or negative error code.
 */
int lite_mcu_init(lite_mcu_ctx_t* ctx);

/**
 * @brief Return minimum required `arena_buf` size in bytes for a given weight blob.
 * @return Required bytes, or 0 if `model_weights` header is invalid.
 */
size_t lite_mcu_required_arena_bytes(const uint8_t* model_weights);

/**
 * @brief Encode UTF-8 text into L2-normalized symmetric INT8 vector (`[-127, 127]`).
 *        Zero malloc, zero floating-point instructions; bit-exact with Python simulator.
 * @param ctx     Initialized runtime context.
 * @param text    NUL-terminated UTF-8 input string (empty strings yield zero vector).
 * @param out_vec Caller buffer of length at least `ctx->embedding_dim`.
 * @return LITE_MCU_OK on success, or negative error code.
 */
int lite_mcu_encode_i8(lite_mcu_ctx_t* ctx, const char* text, int8_t* out_vec);

/**
 * @brief Encode UTF-8 text directly into bitpacked 1-bit binary vector (`sign(v_i >= 0)`).
 * @param ctx      Initialized runtime context.
 * @param text     NUL-terminated UTF-8 input string.
 * @param out_bits Caller buffer of length at least `(ctx->embedding_dim + 31) / 32` words.
 * @return LITE_MCU_OK on success, or negative error code.
 */
int lite_mcu_encode_bits(lite_mcu_ctx_t* ctx, const char* text, uint32_t* out_bits);

/**
 * @brief Compute exact Hamming distance across `words` 32-bit bitpacked words.
 */
uint16_t lite_mcu_hamming_distance(const uint32_t* a, const uint32_t* b, size_t words);

/**
 * @brief Compute integer dot product between two `int8_t` vectors (exact `int32_t`).
 */
int32_t lite_mcu_dot_i8(const int8_t* a, const int8_t* b, uint16_t dim);

/**
 * @brief Route a query embedding against a flat Flash/SRAM table of INT8 intent vectors.
 * @param query_vec   Encoded query vector (`int8_t[dim]`).
 * @param intent_vecs Contiguous array of `num_intents * dim` `int8_t` intent embeddings.
 * @param num_intents Number of candidate intents.
 * @param dim         Embedding dimension.
 * @param out_score   Optional output pointer for winning dot-product score.
 * @param out_margin  Optional output pointer for top1 - top2 score margin.
 * @return Winning intent index (`0 .. num_intents - 1`), or negative error code.
 */
int lite_mcu_route_i8(
    const int8_t* query_vec,
    const int8_t* intent_vecs,
    size_t num_intents,
    uint16_t dim,
    int32_t* out_score,
    int32_t* out_margin
);

#ifdef __cplusplus
}
#endif

#endif /* LITE_MCU_H */
