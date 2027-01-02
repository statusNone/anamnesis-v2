/* SPDX-License-Identifier: MIT
 * Test-only C11 bare-metal mock backend implementing fovea_kv_backend_v1_t.
 * Compiled with -std=c11 -shared -fPIC -O2 -I../fovea-kv/include.
 * Omarchy hygiene: zero <assert.h>, zero assert(), zero abort().
 */
#define _POSIX_C_SOURCE 200809L
#include "fovea_kv.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOCK_VOCAB 257u /* 0..255 byte tokens + 256 EOS */
#define MOCK_EOS 256
#define MOCK_EMBD 8u
#define MOCK_LAYERS 4u

typedef struct {
    char marker_path[512];
    char trace_path[512];
    uint64_t caps;
    uint32_t model_loads;
    uint32_t page_seq;
} mock_ctx_t;

typedef struct {
    uint32_t id;
    size_t n_tokens;
    float beta;
    int32_t pos_offset;
    int mounted;
} mock_page_t;

static char g_dtor_marker[512];

static void append_line(const char *path, const char *line) {
    if (!path || !path[0]) {
        return;
    }
    FILE *fp = fopen(path, "a");
    if (!fp) {
        return;
    }
    fputs(line, fp);
    fputc('\n', fp);
    fclose(fp);
}

__attribute__((destructor)) static void mock_so_destructor(void) {
    if (g_dtor_marker[0]) {
        append_line(g_dtor_marker, "dtor");
    }
}

static void write_err(char *err_buf, size_t err_cap, const char *msg) {
    if (err_buf && err_cap > 0) {
        snprintf(err_buf, err_cap, "%s", msg ? msg : "error");
    }
}

static void mock_destroy(void *raw) {
    mock_ctx_t *ctx = (mock_ctx_t *)raw;
    if (!ctx) {
        return;
    }
    append_line(ctx->marker_path, "destroy");
    free(ctx);
}

static void mock_trap_destroy(void *raw) {
    (void)raw;
    const char *path = getenv("MOCK_BACKEND_DESTROY_MARKER");
    append_line(path, "BAD_DESTROY_CALLED");
}

static const char *mock_last_error(void *raw) {
    (void)raw;
    return "mock backend error";
}

static fovea_kv_status_t mock_describe(void *raw,
                                       fovea_kv_model_info_t *model,
                                       fovea_kv_arch_info_t *arch) {
    mock_ctx_t *ctx = (mock_ctx_t *)raw;
    if (!ctx || !model || !arch) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    memset(model, 0, sizeof(*model));
    model->n_layer = MOCK_LAYERS;
    model->n_embd = MOCK_EMBD;
    model->n_head = 2;
    model->n_head_kv = 1;
    model->vocab_size = MOCK_VOCAB;
    model->resolved_gaze_layer = 2;
    model->resolved_wsig_layer = 1;
    model->model_load_count = ctx->model_loads;
    model->memory_can_shift = false;
    model->open_nvidia_fds = 0;

    memset(arch, 0, sizeof(*arch));
    arch->arch_kind = (ctx->caps & FOVEA_KV_CAP_NOPE_DIMMER)
                          ? FOVEA_KV_HYBRID_RECURRENT_NOPE
                          : FOVEA_KV_PURE_GQA;
    arch->n_layer = MOCK_LAYERS;
    arch->n_global_attn_layers = MOCK_LAYERS;
    arch->is_hybrid = true;
    arch->is_nope = (ctx->caps & FOVEA_KV_CAP_NOPE_DIMMER) != 0;
    arch->rope_bokeh_supported = (ctx->caps & FOVEA_KV_CAP_ROPE_BOKEH) != 0;
    arch->kv_bytes_per_token = 16;
    arch->global_attn_mask[0] = 0x0f;
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_tokenize(void *raw,
                                       const char *text,
                                       bool special,
                                       int32_t *ids,
                                       size_t cap,
                                       size_t *count) {
    (void)raw;
    (void)special;
    if (!text || !count) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    size_t len = strlen(text);
    *count = len;
    if (!ids) {
        return FOVEA_KV_OK;
    }
    if (cap < len) {
        return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
    }
    for (size_t i = 0; i < len; ++i) {
        ids[i] = (int32_t)(unsigned char)text[i];
    }
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_detokenize(void *raw,
                                         const int32_t *ids,
                                         size_t n,
                                         char *text,
                                         size_t cap,
                                         size_t *length) {
    (void)raw;
    if (!length || (n > 0 && !ids)) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    size_t out_len = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] >= 0 && ids[i] < 256) {
            out_len += 1;
        }
    }
    *length = out_len;
    if (!text) {
        return FOVEA_KV_OK;
    }
    if (cap < out_len + 1) {
        return FOVEA_KV_ERR_BUFFER_TOO_SMALL;
    }
    size_t pos = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] >= 0 && ids[i] < 256) {
            text[pos++] = (char)(unsigned char)ids[i];
        }
    }
    text[pos] = '\0';
    return FOVEA_KV_OK;
}

static void fill_sig(const int32_t *ids, size_t n, float *out, size_t width) {
    for (size_t d = 0; d < width; ++d) {
        out[d] = 0.0f;
    }
    for (size_t i = 0; i < n; ++i) {
        size_t bucket = (size_t)(ids[i] & 0x7f) % width;
        out[bucket] += 1.0f;
    }
    float norm2 = 0.0f;
    for (size_t d = 0; d < width; ++d) {
        norm2 += out[d] * out[d];
    }
    if (norm2 <= 0.0f) {
        out[0] = 1.0f;
        return;
    }
    float inv = 1.0f / sqrtf(norm2);
    for (size_t d = 0; d < width; ++d) {
        out[d] *= inv;
    }
}

static fovea_kv_status_t mock_encode(void *raw,
                                     const int32_t *ids,
                                     size_t n,
                                     size_t prefix,
                                     void **page) {
    mock_ctx_t *ctx = (mock_ctx_t *)raw;
    if (!ctx || !ids || !page || prefix > n) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    mock_page_t *p = (mock_page_t *)calloc(1, sizeof(*p));
    if (!p) {
        return FOVEA_KV_ERR_OOM;
    }
    p->id = ++ctx->page_seq;
    p->n_tokens = n - prefix;
    char line[128];
    snprintf(line, sizeof(line), "encode prefix=%zu retained=%zu", prefix, p->n_tokens);
    append_line(ctx->trace_path, line);
    *page = p;
    return FOVEA_KV_OK;
}

static void mock_release_page(void *raw, void *page) {
    (void)raw;
    free(page);
}

static size_t mock_page_bytes(void *raw, const void *page) {
    (void)raw;
    const mock_page_t *p = (const mock_page_t *)page;
    return p ? p->n_tokens * 16u : 0u;
}

static fovea_kv_status_t mock_mount(void *raw, void *page, int32_t pos_offset, float beta) {
    mock_ctx_t *ctx = (mock_ctx_t *)raw;
    mock_page_t *p = (mock_page_t *)page;
    if (!ctx || !p) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    p->pos_offset = pos_offset;
    p->beta = beta;
    p->mounted = 1;
    char line[128];
    snprintf(line, sizeof(line), "mount id=%u offset=%d beta=%.6f", p->id, pos_offset, (double)beta);
    append_line(ctx->trace_path, line);
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_unmount(void *raw, void *page) {
    (void)raw;
    mock_page_t *p = (mock_page_t *)page;
    if (p) {
        p->mounted = 0;
    }
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_clear(void *raw) {
    (void)raw;
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_reset(void *raw) {
    (void)raw;
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_forward(void *raw,
                                      const int32_t *ids,
                                      size_t n,
                                      uint32_t k,
                                      float *logits,
                                      size_t vocab_size,
                                      int32_t tap_layer,
                                      float *last_hidden,
                                      size_t hidden_width) {
    mock_ctx_t *ctx = (mock_ctx_t *)raw;
    if (!ctx || !ids || !n || !logits || vocab_size != MOCK_VOCAB) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    char line[128];
    snprintf(line, sizeof(line), "forward n=%zu k=%u tap=%d", n, k, tap_layer);
    append_line(ctx->trace_path, line);
    for (size_t i = 0; i < vocab_size; ++i) {
        logits[i] = 0.0f;
    }
    /* Deterministic finite continuation: any -> 'M' -> 'O' -> 'C' -> 'K' -> EOS. */
    int32_t last = ids[n - 1];
    int32_t next = (int32_t)'M';
    if (last == (int32_t)'M') {
        next = (int32_t)'O';
    } else if (last == (int32_t)'O') {
        next = (int32_t)'C';
    } else if (last == (int32_t)'C') {
        next = (int32_t)'K';
    } else if (last == (int32_t)'K') {
        next = MOCK_EOS;
    }
    logits[next] = 10.0f;
    if (last_hidden && hidden_width >= MOCK_EMBD) {
        fill_sig(ids, n, last_hidden, MOCK_EMBD);
    }
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_sample(void *raw,
                                     const float *logits,
                                     size_t vocab_size,
                                     int32_t *token) {
    (void)raw;
    if (!logits || !vocab_size || !token) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    size_t best = 0;
    float best_v = logits[0];
    for (size_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    *token = (best == MOCK_EOS) ? -1 : (int32_t)best;
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_gaze(void *raw,
                                   const void *page,
                                   uint32_t layer,
                                   float *mass) {
    (void)raw;
    (void)page;
    (void)layer;
    if (!mass) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    *mass = 0.25f;
    return FOVEA_KV_OK;
}

static fovea_kv_status_t mock_wsig(void *raw,
                                   const int32_t *ids,
                                   size_t n,
                                   uint32_t layer,
                                   bool early_abort,
                                   uint32_t k,
                                   float *out,
                                   size_t width) {
    (void)raw;
    (void)layer;
    (void)early_abort;
    (void)k;
    if (!ids || !out || width < MOCK_EMBD) {
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    fill_sig(ids, n, out, MOCK_EMBD);
    return FOVEA_KV_OK;
}

static void populate_vtable(fovea_kv_backend_v1_t *v, const char *name, uint64_t caps) {
    memset(v, 0, sizeof(*v));
    v->struct_size = sizeof(*v);
    v->abi_version = FOVEA_KV_BACKEND_ABI_V1;
    v->capabilities = caps;
    v->name = name;
    v->destroy = mock_destroy;
    v->last_error = mock_last_error;
    v->describe = mock_describe;
    v->tokenize = mock_tokenize;
    v->detokenize = mock_detokenize;
    v->encode = mock_encode;
    v->release_page = mock_release_page;
    v->page_bytes = mock_page_bytes;
    v->mount = mock_mount;
    v->unmount = mock_unmount;
    v->clear = mock_clear;
    v->reset = mock_reset;
    v->forward = mock_forward;
    v->sample = mock_sample;
    if (caps & FOVEA_KV_CAP_GAZE) {
        v->gaze = mock_gaze;
    }
    if (caps & FOVEA_KV_CAP_WSIG_TAP) {
        v->wsig = mock_wsig;
    }
}

static int32_t open_impl(const char *model_path,
                         const fovea_kv_config_t *cfg,
                         fovea_kv_backend_v1_t *out_vtable,
                         void **out_ctx,
                         char *err_buf,
                         size_t err_cap,
                         const char *name,
                         uint64_t caps) {
    (void)model_path;
    (void)cfg;
    if (!out_vtable || !out_ctx) {
        write_err(err_buf, err_cap, "null out pointer");
        return FOVEA_KV_ERR_INVALID_ARG;
    }
    mock_ctx_t *ctx = (mock_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        write_err(err_buf, err_cap, "oom");
        return FOVEA_KV_ERR_OOM;
    }
    ctx->caps = caps;
    ctx->model_loads = 1;
    const char *marker = getenv("MOCK_BACKEND_DESTROY_MARKER");
    if (marker && marker[0]) {
        snprintf(ctx->marker_path, sizeof(ctx->marker_path), "%s", marker);
        snprintf(g_dtor_marker, sizeof(g_dtor_marker), "%s", marker);
    }
    const char *trace = getenv("MOCK_BACKEND_TRACE");
    if (trace && trace[0]) {
        snprintf(ctx->trace_path, sizeof(ctx->trace_path), "%s", trace);
    }
    populate_vtable(out_vtable, name, caps);
    *out_ctx = ctx;
    return FOVEA_KV_OK;
}

int32_t anamnesis_backend_open_v1(const char *model_path,
                                  const fovea_kv_config_t *cfg,
                                  fovea_kv_backend_v1_t *out_vtable,
                                  void **out_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    const uint64_t caps = FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_NOPE_DIMMER |
                          FOVEA_KV_CAP_GAZE | FOVEA_KV_CAP_WSIG_TAP |
                          FOVEA_KV_CAP_ELASTIC_LOOPS;
    return open_impl(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap, "mock-dory-v1", caps);
}

int32_t mock_open_minimal(const char *model_path,
                          const fovea_kv_config_t *cfg,
                          fovea_kv_backend_v1_t *out_vtable,
                          void **out_ctx,
                          char *err_buf,
                          size_t err_cap) {
    const uint64_t caps = FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_WSIG_TAP;
    return open_impl(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap, "mock-minimal-v1",
                     caps);
}

int32_t mock_open_rope_bokeh(const char *model_path,
                             const fovea_kv_config_t *cfg,
                             fovea_kv_backend_v1_t *out_vtable,
                             void **out_ctx,
                             char *err_buf,
                             size_t err_cap) {
    const uint64_t caps = FOVEA_KV_CAP_PAGE_TABLE | FOVEA_KV_CAP_ROPE_BOKEH | FOVEA_KV_CAP_WSIG_TAP;
    return open_impl(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap, "mock-rope-bokeh-v1",
                     caps);
}

int32_t mock_open_page_table_only(const char *model_path,
                                  const fovea_kv_config_t *cfg,
                                  fovea_kv_backend_v1_t *out_vtable,
                                  void **out_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    const uint64_t caps = FOVEA_KV_CAP_PAGE_TABLE;
    return open_impl(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap, "mock-pt-only-v1",
                     caps);
}

int32_t mock_open_bad_struct_size(const char *model_path,
                                  const fovea_kv_config_t *cfg,
                                  fovea_kv_backend_v1_t *out_vtable,
                                  void **out_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        free(*out_ctx);
        *out_ctx = (void *)(uintptr_t)0xdeadbeefu;
        out_vtable->destroy = mock_trap_destroy;
        out_vtable->struct_size += 8;
        g_dtor_marker[0] = '\0';
    }
    return rc;
}

int32_t mock_open_bad_abi(const char *model_path,
                          const fovea_kv_config_t *cfg,
                          fovea_kv_backend_v1_t *out_vtable,
                          void **out_ctx,
                          char *err_buf,
                          size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        free(*out_ctx);
        *out_ctx = (void *)(uintptr_t)0xdeadbeefu;
        out_vtable->destroy = mock_trap_destroy;
        out_vtable->abi_version = 99u;
        g_dtor_marker[0] = '\0';
    }
    return rc;
}

int32_t mock_open_missing_forward(const char *model_path,
                                  const fovea_kv_config_t *cfg,
                                  fovea_kv_backend_v1_t *out_vtable,
                                  void **out_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        out_vtable->forward = NULL;
    }
    return rc;
}

int32_t mock_open_missing_page_bytes(const char *model_path,
                                     const fovea_kv_config_t *cfg,
                                     fovea_kv_backend_v1_t *out_vtable,
                                     void **out_ctx,
                                     char *err_buf,
                                     size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        out_vtable->page_bytes = NULL;
    }
    return rc;
}

int32_t mock_open_cap_mismatch_gaze(const char *model_path,
                                    const fovea_kv_config_t *cfg,
                                    fovea_kv_backend_v1_t *out_vtable,
                                    void **out_ctx,
                                    char *err_buf,
                                    size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        out_vtable->gaze = NULL;
    }
    return rc;
}

int32_t mock_open_cap_mismatch_ckvp(const char *model_path,
                                    const fovea_kv_config_t *cfg,
                                    fovea_kv_backend_v1_t *out_vtable,
                                    void **out_ctx,
                                    char *err_buf,
                                    size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        out_vtable->capabilities |= FOVEA_KV_CAP_CKVP_WARM;
        out_vtable->save_ckvp = NULL;
        out_vtable->load_ckvp = NULL;
    }
    return rc;
}

int32_t mock_open_fail_status(const char *model_path,
                              const fovea_kv_config_t *cfg,
                              fovea_kv_backend_v1_t *out_vtable,
                              void **out_ctx,
                              char *err_buf,
                              size_t err_cap) {
    (void)model_path;
    (void)cfg;
    (void)out_vtable;
    (void)out_ctx;
    write_err(err_buf, err_cap, "custom mock open failure");
    return FOVEA_KV_ERR_IO;
}

static fovea_kv_status_t mock_wsig_fail(void *raw,
                                        const int32_t *ids,
                                        size_t n,
                                        uint32_t layer,
                                        bool early_abort,
                                        uint32_t k,
                                        float *out,
                                        size_t width) {
    (void)raw;
    (void)ids;
    (void)n;
    (void)layer;
    (void)early_abort;
    (void)k;
    (void)out;
    (void)width;
    return FOVEA_KV_ERR_IO;
}

int32_t mock_open_fail_wsig(const char *model_path,
                            const fovea_kv_config_t *cfg,
                            fovea_kv_backend_v1_t *out_vtable,
                            void **out_ctx,
                            char *err_buf,
                            size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        out_vtable->wsig = mock_wsig_fail;
    }
    return rc;
}

int32_t mock_open_null_ctx(const char *model_path,
                           const fovea_kv_config_t *cfg,
                           fovea_kv_backend_v1_t *out_vtable,
                           void **out_ctx,
                           char *err_buf,
                           size_t err_cap) {
    int32_t rc = anamnesis_backend_open_v1(model_path, cfg, out_vtable, out_ctx, err_buf, err_cap);
    if (rc == FOVEA_KV_OK) {
        free(*out_ctx);
        *out_ctx = NULL;
        g_dtor_marker[0] = '\0';
    }
    return rc;
}
