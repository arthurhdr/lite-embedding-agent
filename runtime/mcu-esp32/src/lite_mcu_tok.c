/**
 * @file lite_mcu_tok.c
 * @brief Bit-exact dictionary-free UTF-8 normalizer and FNV-1a signed n-gram hasher.
 *
 * Matches `lab/src/lite_lab/mcu/hash_tokenizer.py` byte-for-byte with zero malloc.
 */

#include "lite_mcu_internal.h"

#define FNV1A_32_OFFSET_BASIS ((uint32_t)0x811C9DC5u)
#define FNV1A_32_PRIME        ((uint32_t)0x01000193u)

static uint8_t fold_latin1_c3(uint8_t trail) {
    switch (trail) {
        case 0x80u: case 0x81u: case 0x82u: case 0x83u: case 0x84u: case 0x85u:
        case 0xA0u: case 0xA1u: case 0xA2u: case 0xA3u: case 0xA4u: case 0xA5u:
            return (uint8_t)'a';
        case 0x87u: case 0xA7u:
            return (uint8_t)'c';
        case 0x88u: case 0x89u: case 0x8Au: case 0x8Bu:
        case 0xA8u: case 0xA9u: case 0xAAu: case 0xABu:
            return (uint8_t)'e';
        case 0x8Cu: case 0x8Du: case 0x8Eu: case 0x8Fu:
        case 0xACu: case 0xADu: case 0xAEu: case 0xAFu:
            return (uint8_t)'i';
        case 0x91u: case 0xB1u:
            return (uint8_t)'n';
        case 0x92u: case 0x93u: case 0x94u: case 0x95u: case 0x96u:
        case 0xB2u: case 0xB3u: case 0xB4u: case 0xB5u: case 0xB6u:
            return (uint8_t)'o';
        case 0x99u: case 0x9Au: case 0x9Bu: case 0x9Cu:
        case 0xB9u: case 0xBAu: case 0xBBu: case 0xBCu:
            return (uint8_t)'u';
        case 0x9Du: case 0xBDu: case 0xBFu:
            return (uint8_t)'y';
        default:
            return 0u;
    }
}

static uint32_t fnv1a_32_update(uint32_t h, const uint8_t* data, size_t len) {
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint32_t)data[i];
        h *= FNV1A_32_PRIME;
    }
    return h;
}

static uint32_t fnv1a_32_tagged(const uint8_t* data, size_t len, uint8_t tag) {
    uint32_t h = FNV1A_32_OFFSET_BASIS;
    h ^= (uint32_t)tag;
    h *= FNV1A_32_PRIME;
    return fnv1a_32_update(h, data, len);
}

static uint32_t fnv1a_32_bigram(
    const uint8_t* w1,
    size_t len1,
    const uint8_t* w2,
    size_t len2
) {
    uint32_t h = FNV1A_32_OFFSET_BASIS;
    const uint8_t sep = (uint8_t)'_';
    h ^= (uint32_t)'b';
    h *= FNV1A_32_PRIME;
    h = fnv1a_32_update(h, w1, len1);
    h = fnv1a_32_update(h, &sep, 1u);
    h = fnv1a_32_update(h, w2, len2);
    return h;
}

size_t lite_mcu_normalize_utf8(const char* raw_utf8, uint8_t* out_buf, size_t max_len) {
    if (raw_utf8 == NULL || out_buf == NULL || max_len <= 1u) {
        return 0u;
    }
    const size_t limit = max_len - 1u;
    const uint8_t* src = (const uint8_t*)raw_utf8;
    size_t out_len = 0u;
    size_t i = 0u;
    int pending_space = 0;

    while (src[i] != 0u && out_len < limit) {
        const uint8_t b = src[i];
        uint8_t ch = 0u;

        if (b >= 0x41u && b <= 0x5Au) {
            ch = (uint8_t)(b + 32u);
            i += 1u;
        } else if ((b >= 0x61u && b <= 0x7Au) || (b >= 0x30u && b <= 0x39u)) {
            ch = b;
            i += 1u;
        } else if (b == 0xC3u && src[i + 1u] != 0u) {
            ch = fold_latin1_c3(src[i + 1u]);
            i += 2u;
        } else {
            i += 1u;
            if ((b & 0xC0u) == 0x80u) {
                continue;
            }
            ch = 0u;
        }

        if (ch != 0u) {
            if (pending_space && out_len > 0u) {
                if (out_len + 1u >= limit) {
                    break;
                }
                out_buf[out_len++] = 0x20u;
            }
            out_buf[out_len++] = ch;
            pending_space = 0;
        } else if (out_len > 0u) {
            pending_space = 1;
        }
    }

    return out_len;
}

static void accumulate_hash(
    uint32_t h,
    uint32_t mask,
    uint16_t dim,
    const int8_t* embed_table,
    int32_t* acc
) {
    const uint32_t bucket = h & mask;
    const size_t base = (size_t)bucket * (size_t)dim;
    const int8_t* row = &embed_table[base];
    if (((h >> 31) & 1u) != 0u) {
        for (uint16_t d = 0u; d < dim; ++d) {
            acc[d] -= (int32_t)row[d];
        }
    } else {
        for (uint16_t d = 0u; d < dim; ++d) {
            acc[d] += (int32_t)row[d];
        }
    }
}

size_t lite_mcu_hash_and_accumulate(
    const char* raw_utf8,
    uint8_t* padded_buf,
    size_t max_norm_bytes,
    uint32_t num_buckets,
    uint16_t dim,
    const int8_t* embed_table,
    int32_t* acc
) {
    uint8_t* norm = &padded_buf[1];
    const size_t norm_len = lite_mcu_normalize_utf8(raw_utf8, norm, max_norm_bytes);
    if (norm_len == 0u) {
        return 0u;
    }

    padded_buf[0] = 0x20u;
    padded_buf[norm_len + 1u] = 0x20u;
    const size_t plen = norm_len + 2u;
    const uint32_t mask = num_buckets - 1u;
    size_t count = 0u;

    /* 1. Character 3-grams */
    for (size_t pos = 0u; pos + 3u <= plen; ++pos) {
        const uint32_t h = fnv1a_32_tagged(&padded_buf[pos], 3u, (uint8_t)'3');
        accumulate_hash(h, mask, dim, embed_table, acc);
        count += 1u;
    }

    /* 2. Character 4-grams */
    for (size_t pos = 0u; pos + 4u <= plen; ++pos) {
        const uint32_t h = fnv1a_32_tagged(&padded_buf[pos], 4u, (uint8_t)'4');
        accumulate_hash(h, mask, dim, embed_table, acc);
        count += 1u;
    }

    /* 3. Word unigrams & 4. Adjacent word bigrams (len >= 2) */
    size_t w_start = 0u;
    size_t prev_start = 0u;
    size_t prev_len = 0u;
    int has_prev = 0;

    for (size_t pos = 0u; pos <= norm_len; ++pos) {
        if (pos == norm_len || norm[pos] == 0x20u) {
            if (pos > w_start) {
                const size_t w_len = pos - w_start;
                if (w_len >= 2u) {
                    const uint32_t hw = fnv1a_32_tagged(&norm[w_start], w_len, (uint8_t)'w');
                    /* 2x weight for word unigrams & bigrams to sharpen polarity tokens */
                    accumulate_hash(hw, mask, dim, embed_table, acc);
                    accumulate_hash(hw, mask, dim, embed_table, acc);
                    count += 2u;

                    if (has_prev) {
                        const uint32_t hb = fnv1a_32_bigram(
                            &norm[prev_start],
                            prev_len,
                            &norm[w_start],
                            w_len
                        );
                        accumulate_hash(hb, mask, dim, embed_table, acc);
                        accumulate_hash(hb, mask, dim, embed_table, acc);
                        count += 2u;
                    }
                    prev_start = w_start;
                    prev_len = w_len;
                    has_prev = 1;
                }
            }
            w_start = pos + 1u;
        }
    }

    return count;
}
