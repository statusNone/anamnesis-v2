/* SPDX-License-Identifier: MIT
 * Test-only pure C11 Fovea Compass v2.4.0 mock shared library.
 * Compiled with -std=c11 -shared -fPIC -O2 -I../fovea-kv/include.
 * Omarchy hygiene: zero <assert.h>, zero assert(), zero abort(), zero CUDA.
 */
#define _POSIX_C_SOURCE 200809L
#include "fovea_kv_compass.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct fovea_kv_compass_s {
    int32_t  hidden_dim;
    int32_t  proj_dim;
    int32_t  max_landmarks;
    int32_t  n_active;
    int32_t  wpk_loaded;
    float    ema_alpha;
    float    lambda_hub;
    uint64_t seq;
    uint16_t *wpk_f16;
    float    *wpk_bias;
    uint16_t *centroids_f16;
    uint32_t *ids;
    uint8_t  *kinds;
    float    *hub_bias;
};

static int f16_bits_is_finite(uint16_t bits) {
    return ((bits >> 10) & 0x1fu) != 31u;
}

static float f16_bits_to_f32(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits >> 15) << 31;
    uint32_t exp  = (uint32_t)((bits >> 10) & 0x1fu);
    uint32_t mant = (uint32_t)(bits & 0x03ffu);
    uint32_t out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e -= 1;
            }
            mant &= 0x03ffu;
            out_bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        return 0.0f;
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out_bits, sizeof(f));
    return f;
}

uint32_t fovea_kv_compass_abi_version(void) {
    return FOVEA_KV_COMPASS_ABI_VERSION;
}

fovea_kv_compass_t *fovea_kv_compass_create(
    int32_t hidden_dim,
    int32_t proj_dim,
    int32_t max_landmarks,
    int32_t top_k) {
    if (hidden_dim <= 0 || proj_dim <= 0 || max_landmarks <= 0 || top_k != (int32_t)FOVEA_KV_COMPASS_TOP_K) {
        return NULL;
    }
    fovea_kv_compass_t *ctx = (fovea_kv_compass_t *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        return NULL;
    }
    ctx->hidden_dim = hidden_dim;
    ctx->proj_dim = proj_dim;
    ctx->max_landmarks = max_landmarks;
    ctx->ema_alpha = 1.0f;
    ctx->lambda_hub = 1.0f;
    ctx->wpk_f16 = (uint16_t *)calloc((size_t)proj_dim * (size_t)hidden_dim, sizeof(uint16_t));
    ctx->wpk_bias = (float *)calloc((size_t)proj_dim, sizeof(float));
    ctx->centroids_f16 = (uint16_t *)calloc((size_t)max_landmarks * (size_t)proj_dim, sizeof(uint16_t));
    ctx->ids = (uint32_t *)calloc((size_t)max_landmarks, sizeof(uint32_t));
    ctx->kinds = (uint8_t *)calloc((size_t)max_landmarks, sizeof(uint8_t));
    ctx->hub_bias = (float *)calloc((size_t)max_landmarks, sizeof(float));
    if (!ctx->wpk_f16 || !ctx->wpk_bias || !ctx->centroids_f16 || !ctx->ids || !ctx->kinds || !ctx->hub_bias) {
        fovea_kv_compass_destroy(ctx);
        return NULL;
    }
    return ctx;
}

void fovea_kv_compass_destroy(fovea_kv_compass_t *ctx) {
    if (!ctx) {
        return;
    }
    free(ctx->wpk_f16);
    free(ctx->wpk_bias);
    free(ctx->centroids_f16);
    free(ctx->ids);
    free(ctx->kinds);
    free(ctx->hub_bias);
    free(ctx);
}

int32_t fovea_kv_compass_load_wpk_f16(
    fovea_kv_compass_t *ctx,
    const uint16_t     *W_pk_f16_rowmajor,
    const float        *bias_f32_opt) {
    if (!ctx || !W_pk_f16_rowmajor) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    size_t total = (size_t)ctx->proj_dim * (size_t)ctx->hidden_dim;
    for (size_t i = 0; i < total; ++i) {
        if (!f16_bits_is_finite(W_pk_f16_rowmajor[i])) {
            return FOVEA_KV_COMPASS_ERR_ARG;
        }
    }
    if (bias_f32_opt) {
        for (int32_t r = 0; r < ctx->proj_dim; ++r) {
            if (!isfinite(bias_f32_opt[r])) {
                return FOVEA_KV_COMPASS_ERR_ARG;
            }
        }
    }
    memcpy(ctx->wpk_f16, W_pk_f16_rowmajor, total * sizeof(uint16_t));
    if (bias_f32_opt) {
        memcpy(ctx->wpk_bias, bias_f32_opt, (size_t)ctx->proj_dim * sizeof(float));
    } else {
        memset(ctx->wpk_bias, 0, (size_t)ctx->proj_dim * sizeof(float));
    }
    ctx->wpk_loaded = 1;
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_kv_compass_upload_landmarks_f16(
    fovea_kv_compass_t *ctx,
    int32_t             count,
    const uint16_t     *L_unit_f16,
    const uint32_t     *ids,
    const uint8_t      *kinds) {
    if (!ctx || count < 0 || count > ctx->max_landmarks) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (count > 0 && (!L_unit_f16 || !ids || !kinds)) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    memset(ctx->centroids_f16, 0, (size_t)ctx->max_landmarks * (size_t)ctx->proj_dim * sizeof(uint16_t));
    memset(ctx->ids, 0xFF, (size_t)ctx->max_landmarks * sizeof(uint32_t));
    memset(ctx->kinds, 0, (size_t)ctx->max_landmarks * sizeof(uint8_t));
    memset(ctx->hub_bias, 0, (size_t)ctx->max_landmarks * sizeof(float));
    if (count > 0) {
        memcpy(ctx->centroids_f16, L_unit_f16, (size_t)count * (size_t)ctx->proj_dim * sizeof(uint16_t));
        memcpy(ctx->ids, ids, (size_t)count * sizeof(uint32_t));
        memcpy(ctx->kinds, kinds, (size_t)count * sizeof(uint8_t));
    }
    ctx->n_active = count;
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_kv_compass_upload_hub_bias_f32(
    fovea_kv_compass_t *ctx,
    int32_t             count,
    const float        *hub_bias,
    float               lambda_hub) {
    if (!ctx || count < 0 || count > ctx->n_active || !isfinite(lambda_hub)) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    if (count > 0 && !hub_bias) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    memset(ctx->hub_bias, 0, (size_t)ctx->max_landmarks * sizeof(float));
    for (int32_t i = 0; i < count; ++i) {
        if (!isfinite(hub_bias[i])) {
            return FOVEA_KV_COMPASS_ERR_ARG;
        }
        /* Safety invariant: apply CSLS hub_bias strictly on TOPIC slots. */
        if (ctx->kinds[i] == FOVEA_KV_LM_TOPIC) {
            ctx->hub_bias[i] = hub_bias[i];
        }
    }
    ctx->lambda_hub = lambda_hub;
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_kv_compass_set_ema(fovea_kv_compass_t *ctx, float alpha) {
    if (!ctx || !isfinite(alpha) || alpha <= 0.0f || alpha > 1.0f) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    ctx->ema_alpha = alpha;
    return FOVEA_KV_COMPASS_OK;
}

int32_t fovea_kv_compass_eval_host(
    fovea_kv_compass_t     *ctx,
    const float            *h_hidden_f32,
    int32_t                 n_rows,
    int32_t                 pool_mode,
    fovea_kv_compass_hit_t *out_hit) {
    (void)pool_mode;
    if (!ctx || !h_hidden_f32 || n_rows <= 0 || !out_hit) {
        return FOVEA_KV_COMPASS_ERR_ARG;
    }
    /* Match real fovea-kv v2.4.0 semantics: reject eval_host before load_wpk_f16. */
    if (!ctx->wpk_loaded) {
        return FOVEA_KV_COMPASS_ERR_STATE;
    }
    memset(out_hit, 0, sizeof(*out_hit));
    ctx->seq += 1u;
    out_hit->seq = ctx->seq;
    out_hit->n_active = (uint32_t)ctx->n_active;
    out_hit->action_id = FOVEA_KV_COMPASS_INVALID_ID;
    out_hit->mounted_id = FOVEA_KV_COMPASS_INVALID_ID;
    out_hit->topic_id = FOVEA_KV_COMPASS_INVALID_ID;
    out_hit->topic_score = -1e9f;
    out_hit->topic_second_score = -1e9f;
    for (uint32_t k = 0; k < FOVEA_KV_COMPASS_TOP_K; ++k) {
        out_hit->top_ids[k] = FOVEA_KV_COMPASS_INVALID_ID;
        out_hit->top_scores[k] = -1e9f;
    }

    float *z = (float *)calloc((size_t)ctx->proj_dim, sizeof(float));
    if (!z) {
        return FOVEA_KV_COMPASS_ERR_OOM;
    }
    for (int32_t r = 0; r < ctx->proj_dim; ++r) {
        float acc = ctx->wpk_bias[r];
        const uint16_t *wrow = ctx->wpk_f16 + (size_t)r * (size_t)ctx->hidden_dim;
        for (int32_t c = 0; c < ctx->hidden_dim; ++c) {
            acc += f16_bits_to_f32(wrow[c]) * h_hidden_f32[c];
        }
        z[r] = acc;
    }
    for (int32_t i = 0; i < ctx->n_active; ++i) {
        if (ctx->kinds[i] == FOVEA_KV_LM_EMPTY || ctx->ids[i] == FOVEA_KV_COMPASS_INVALID_ID) {
            continue;
        }
        float dot = 0.0f;
        const uint16_t *row = ctx->centroids_f16 + (size_t)i * (size_t)ctx->proj_dim;
        for (int32_t c = 0; c < ctx->proj_dim; ++c) {
            dot += z[c] * f16_bits_to_f32(row[c]);
        }
        if (ctx->kinds[i] == FOVEA_KV_LM_TOPIC) {
            dot -= ctx->lambda_hub * ctx->hub_bias[i];
            if (dot > out_hit->topic_score) {
                out_hit->topic_second_score = out_hit->topic_score;
                out_hit->topic_score = dot;
                out_hit->topic_id = ctx->ids[i];
            } else if (dot > out_hit->topic_second_score) {
                out_hit->topic_second_score = dot;
            }
        }
    }
    free(z);
    return FOVEA_KV_COMPASS_OK;
}
