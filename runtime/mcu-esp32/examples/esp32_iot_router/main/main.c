/**
 * @file main.c
 * @brief ESP-IDF Example: Zero-malloc offline PT-BR/EN IoT semantic router (< 8 KB SRAM).
 *
 * Pre-generates `lite_mcu_weights.h` via:
 *   cd lab && uv run python -m lite_lab.mcu.trainer --config ../configs/tier3_mcu_esp32.yaml
 * Then build & flash with ESP-IDF:
 *   idf.py set-target esp32s3 && idf.py build flash monitor
 */

#include <stdio.h>
#include <stdint.h>

#include "lite_mcu.h"
#include "lite_mcu_weights.h"

#ifdef ESP_PLATFORM
#include "esp_log.h"
#include "esp_timer.h"
#endif

#define NUM_INTENTS 6u
#define EMBED_DIM   64u

/* Static SRAM workspace: zero dynamic heap allocations! */
static uint8_t s_arena[LITE_MCU_DEFAULT_ARENA_BYTES];
static int8_t s_intent_vecs[NUM_INTENTS * EMBED_DIM];
static int8_t s_query_vec[EMBED_DIM];

static const char* const s_intent_names[NUM_INTENTS] = {
    "office_lights_off",
    "office_lights_on",
    "living_room_ac_cool",
    "front_door_lock",
    "kitchen_power_check",
    "bedroom_curtains_close",
};

static const char* const s_intent_texts[NUM_INTENTS] = {
    "Turn off all lights in the office",
    "Turn on the office ceiling lights",
    "Start air conditioner cooling in the living room",
    "Lock the smart electronic front door lock",
    "Check smart plug wattage power draw in the kitchen",
    "Close the motorized curtains in the bedroom",
};

static const char* const s_demo_queries[] = {
    "apagar as luzes do escritorio agora",
    "tá muito escuro aqui, acende a luz do escritório",
    "ligar o ar condicionado da sala para esfriar",
    "trancar a fechadura da porta da frente",
    "qual o consumo de energia da tomada da cozinha?",
    "fechar as cortinas do quarto por favor",
};

void app_main(void) {
    lite_mcu_ctx_t ctx = {
        .model_weights = lite_mcu_weights_blob,
        .arena_buf = s_arena,
        .arena_size = sizeof(s_arena),
        .embedding_dim = 0u,
    };

    const int rc = lite_mcu_init(&ctx);
    if (rc != LITE_MCU_OK || ctx.embedding_dim != EMBED_DIM) {
        printf("lite_mcu_init failed: rc=%d dim=%u\n", rc, (unsigned)ctx.embedding_dim);
        return;
    }

    /* Encode canonical intent table once at boot into static SRAM (384 bytes total!) */
    for (size_t i = 0u; i < NUM_INTENTS; ++i) {
        (void)lite_mcu_encode_i8(&ctx, s_intent_texts[i], &s_intent_vecs[i * EMBED_DIM]);
    }

    printf(
        "lite-mcu ready! Flash=%zu KB | Static SRAM arena=%zu B | Intent table=%zu B\n",
        (size_t)(LITE_MCU_WEIGHTS_BLOB_LEN / 1024u),
        lite_mcu_required_arena_bytes(ctx.model_weights),
        sizeof(s_intent_vecs)
    );

    const size_t n_queries = sizeof(s_demo_queries) / sizeof(s_demo_queries[0]);
    for (size_t q = 0u; q < n_queries; ++q) {
#ifdef ESP_PLATFORM
        const int64_t t0 = esp_timer_get_time();
#endif
        (void)lite_mcu_encode_i8(&ctx, s_demo_queries[q], s_query_vec);
        int32_t score = 0;
        int32_t margin = 0;
        const int best = lite_mcu_route_i8(
            s_query_vec,
            s_intent_vecs,
            NUM_INTENTS,
            EMBED_DIM,
            &score,
            &margin
        );
#ifdef ESP_PLATFORM
        const int64_t dt_us = esp_timer_get_time() - t0;
        printf(
            "[%lld us] \"%s\" -> %s (dot=%ld, margin=%ld)\n",
            (long long)dt_us,
            s_demo_queries[q],
            (best >= 0) ? s_intent_names[best] : "ERR",
            (long)score,
            (long)margin
        );
#else
        printf(
            "\"%s\" -> %s (dot=%d, margin=%d)\n",
            s_demo_queries[q],
            (best >= 0) ? s_intent_names[best] : "ERR",
            score,
            margin
        );
#endif
    }
}

#ifndef ESP_PLATFORM
int main(void) {
    app_main();
    return 0;
}
#endif
