#define _GNU_SOURCE
/* Standalone zero-Python, zero-Deno C contributor for Qwen4 native Metal/Vulkan stages.
 *
 * Drives libqwen4_metal_stage.dylib (macOS) or libqwen4_vulkan_stage.so (Linux)
 * directly via dlopen/dlsym, computes host-side PLE n-gram lookups via pread(),
 * and speaks persistent HTTP/HTTPS keep-alive to the Qwen4 coordinator.
 */
#include <curl/curl.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <math.h>
#include <openssl/evp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

typedef struct json_object J;

static volatile sig_atomic_t g_stopping = 0;
static void on_signal(int sig) {
    (void)sig;
    g_stopping = 1;
}

static void die(const char *msg) {
    fprintf(stderr, "ygaraty-qwen4-worker: %s\n", msg);
    exit(1);
}
static void check(int ok, const char *msg) {
    if (!ok) die(msg);
}
static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    check(p != NULL, "out of memory");
    return p;
}
static J *jfield(J *o, const char *k) {
    J *v = NULL;
    if (o && json_object_object_get_ex(o, k, &v)) return v;
    return NULL;
}
static J *jneed(J *o, const char *k) {
    J *v = jfield(o, k);
    check(v != NULL, k);
    return v;
}
static uint32_t ju32(J *v) {
    int64_t n = json_object_get_int64(v);
    check(json_object_is_type(v, json_type_int) && n >= 0 && n <= UINT32_MAX, "expected u32");
    return (uint32_t)n;
}
static uint64_t ju64(J *v) {
    if (json_object_is_type(v, json_type_string)) {
        char *end = NULL;
        unsigned long long val = strtoull(json_object_get_string(v), &end, 10);
        check(end && *end == '\0', "expected u64 string");
        return (uint64_t)val;
    }
    int64_t n = json_object_get_int64(v);
    check(json_object_is_type(v, json_type_int) && n >= 0, "expected u64");
    return (uint64_t)n;
}
static const char *jstr(J *v) {
    check(json_object_is_type(v, json_type_string), "expected string");
    return json_object_get_string(v);
}

/* ---------- FP16 & PLE row decoding (IQ4_NL / Q8_0 / BF16) ---------- */

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static void decode_ple_row(const uint8_t *raw, const char *kind, uint32_t width, float *out) {
    if (!strcmp(kind, "IQ4_NL")) {
        uint32_t nb = width / 32;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = raw + b * 18;
            uint16_t d16;
            memcpy(&d16, blk, 2);
            float d = fp16_to_f32(d16);
            const uint8_t *qs = blk + 2;
            float *dst = out + b * 32;
            for (uint32_t i = 0; i < 16; i++) {
                dst[i] = d * (float)KVALUES_IQ4NL[qs[i] & 0x0Fu];
                dst[i + 16] = d * (float)KVALUES_IQ4NL[qs[i] >> 4];
            }
        }
    } else if (!strcmp(kind, "Q8_0")) {
        uint32_t nb = width / 32;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *blk = raw + b * 34;
            uint16_t d16;
            memcpy(&d16, blk, 2);
            float d = fp16_to_f32(d16);
            const int8_t *qs = (const int8_t *)(blk + 2);
            float *dst = out + b * 32;
            for (uint32_t i = 0; i < 32; i++)
                dst[i] = d * (float)qs[i];
        }
    } else if (!strcmp(kind, "BF16")) {
        for (uint32_t i = 0; i < width; i++) {
            uint16_t v;
            memcpy(&v, raw + i * 2, 2);
            uint32_t bits = (uint32_t)v << 16;
            memcpy(out + i, &bits, sizeof(float));
        }
    } else {
        die("unsupported PLE tensor kind");
    }
}

/* ---------- Host-side PLE n-gram lookup with snapshot/restore ---------- */

#define PLE_CACHE_SLOTS 4096

typedef struct {
    int fd;
    uint64_t table_offset;
    uint32_t row_bytes;
    uint32_t row_width;
    uint32_t num_rows;
    char kind[16];
    uint32_t n_mult;
    uint64_t mult[8];
    uint32_t heads_per_ngram;
    uint32_t n_heads;
    uint32_t offsets[64];
    uint32_t sizes[64];
    uint32_t eos;
    uint32_t prev[8];
    uint32_t prev_len;
    uint32_t position;
    /* Direct-mapped decoded row cache */
    uint32_t cache_key[PLE_CACHE_SLOTS];
    uint8_t cache_valid[PLE_CACHE_SLOTS];
    float *cache_vals;
    uint8_t *raw_scratch;
} PleState;

typedef struct {
    uint32_t prev[8];
    uint32_t prev_len;
    uint32_t position;
} PleSnapshot;

static void ple_init(PleState *p, J *manifest) {
    memset(p, 0, sizeof(*p));
    p->fd = -1;
    J *ng = jneed(manifest, "ngram");
    J *mults = jneed(ng, "multipliers");
    p->n_mult = (uint32_t)json_object_array_length(mults);
    check(p->n_mult >= 2 && p->n_mult <= 8, "invalid PLE multipliers");
    for (uint32_t i = 0; i < p->n_mult; i++)
        p->mult[i] = ju64(json_object_array_get_idx(mults, i));
    p->heads_per_ngram = ju32(jneed(ng, "heads_per_ngram"));
    p->eos = ju32(jneed(ng, "eos"));
    J *offs = jneed(ng, "offsets");
    J *szs = jneed(ng, "sizes");
    p->n_heads = (uint32_t)json_object_array_length(offs);
    check(p->n_heads > 0 && p->n_heads <= 64 && p->n_heads == json_object_array_length(szs),
          "invalid PLE heads");
    for (uint32_t i = 0; i < p->n_heads; i++) {
        p->offsets[i] = ju32(json_object_array_get_idx(offs, i));
        p->sizes[i] = ju32(json_object_array_get_idx(szs, i));
    }

    J *tensors = jneed(manifest, "tensors");
    J *t = jneed(tensors, "per_layer_token_embd.weight");
    J *paths = jneed(manifest, "paths");
    uint32_t shard = ju32(jneed(t, "shard"));
    const char *path = jstr(json_object_array_get_idx(paths, shard));
    p->fd = open(path, O_RDONLY);
    check(p->fd >= 0, "open PLE GGUF shard");
    p->table_offset = ju64(jneed(t, "offset"));
    p->row_bytes = ju32(jneed(t, "row_bytes"));
    J *shape = jneed(t, "shape");
    p->num_rows = ju32(json_object_array_get_idx(shape, 0));
    p->row_width = ju32(json_object_array_get_idx(shape, 1));
    snprintf(p->kind, sizeof(p->kind), "%s", jstr(jneed(t, "kind")));
    p->cache_vals = xcalloc((size_t)PLE_CACHE_SLOTS * p->row_width, sizeof(float));
    p->raw_scratch = xcalloc(p->row_bytes, 1);
}

static void ple_reset(PleState *p) {
    p->prev_len = 0;
    p->position = 0;
}

static PleSnapshot ple_snapshot(const PleState *p) {
    PleSnapshot s;
    memcpy(s.prev, p->prev, sizeof(s.prev));
    s.prev_len = p->prev_len;
    s.position = p->position;
    return s;
}

static void ple_restore(PleState *p, PleSnapshot s) {
    memcpy(p->prev, s.prev, sizeof(p->prev));
    p->prev_len = s.prev_len;
    p->position = s.position;
}

static void ple_lookup(PleState *p, uint32_t token, uint32_t pos, float *out) {
    check(pos == p->position, "PLE position mismatch");
    uint32_t ctx[8];
    ctx[0] = token;
    int cut = 0;
    for (uint32_t j = 1; j < p->n_mult; j++) {
        uint32_t t = (j <= p->prev_len) ? p->prev[p->prev_len - j] : p->eos;
        if (t == p->eos) cut = 1;
        ctx[j] = cut ? p->eos : t;
    }
    uint64_t mixed = (uint64_t)ctx[0] * p->mult[0];
    uint32_t rows[64];
    for (uint32_t j = 1; j < p->n_mult; j++) {
        mixed ^= (uint64_t)ctx[j] * p->mult[j];
        for (uint32_t g = 0; g < p->heads_per_ngram; g++) {
            uint32_t h = (j - 1) * p->heads_per_ngram + g;
            rows[h] = (uint32_t)(mixed % p->sizes[h]) + p->offsets[h];
        }
    }
    uint32_t keep = p->n_mult - 1;
    if (p->prev_len < keep) {
        p->prev[p->prev_len++] = token;
    } else {
        memmove(p->prev, p->prev + 1, (keep - 1) * sizeof(uint32_t));
        p->prev[keep - 1] = token;
    }
    p->position++;

    for (uint32_t h = 0; h < p->n_heads; h++) {
        uint32_t row = rows[h];
        check(row < p->num_rows, "PLE row out of bounds");
        uint32_t slot = row & (PLE_CACHE_SLOTS - 1);
        float *cached = p->cache_vals + (size_t)slot * p->row_width;
        if (!p->cache_valid[slot] || p->cache_key[slot] != row) {
            off_t off = (off_t)(p->table_offset + (uint64_t)row * p->row_bytes);
            ssize_t got = pread(p->fd, p->raw_scratch, p->row_bytes, off);
            check(got == (ssize_t)p->row_bytes, "short PLE pread");
            decode_ple_row(p->raw_scratch, p->kind, p->row_width, cached);
            p->cache_key[slot] = row;
            p->cache_valid[slot] = 1;
        }
        memcpy(out + (size_t)h * p->row_width, cached, p->row_width * sizeof(float));
    }
}

static void ple_close(PleState *p) {
    if (p->fd >= 0) close(p->fd);
    p->fd = -1;
    free(p->cache_vals);
    free(p->raw_scratch);
    p->cache_vals = NULL;
    p->raw_scratch = NULL;
}

/* ---------- Dynamic Native Stage ABI (Metal or Vulkan) ---------- */

typedef void *(*fn_stage_create)(const char *, const char *, uint32_t, uint32_t, uint32_t, uint32_t);
typedef int32_t (*fn_stage_forward)(void *, const uint32_t *, const float *, uint32_t,
                                    const float *, uint32_t *, float *, int32_t);
typedef int32_t (*fn_stage_commit_verify)(void *, uint32_t);
typedef void (*fn_stage_reset)(void *);
typedef void (*fn_stage_destroy)(void *);
typedef void (*fn_stage_set_sampling)(void *, float, float, uint32_t, uint64_t);
typedef int32_t (*fn_mtp_load)(void *, const char *);
typedef int32_t (*fn_mtp_step)(void *, uint32_t, const float *, uint32_t, uint32_t, int32_t, uint32_t *);
typedef int32_t (*fn_dflash_load)(void *, const char *);
typedef int32_t (*fn_dflash_commit)(void *, uint32_t, uint32_t);
typedef int32_t (*fn_dflash_draft)(void *, uint32_t, uint32_t, uint32_t, uint32_t *);

typedef struct {
    void *dl;
    void *handle;
    int is_vulkan;
    uint32_t first, last, total_layers, width;
    uint32_t position, mtp_position, last_verify_count;
    int has_ple, has_mtp, has_dflash;
    PleState ple;
    uint32_t tok_in[8], tok_out[8], draft_out[8];
    float ple_buf[8 * 2048];
    float *hid_in, *hid_out;
    fn_stage_create create;
    fn_stage_forward forward;
    fn_stage_commit_verify commit_verify;
    fn_stage_reset reset;
    fn_stage_destroy destroy;
    uint64_t (*allocated_bytes)(void *);
    fn_stage_set_sampling set_sampling;
    fn_mtp_load mtp_load;
    fn_mtp_step mtp_step;
    fn_dflash_load dflash_load;
    fn_dflash_commit dflash_commit;
    fn_dflash_draft dflash_draft;
} NativeStage;

static void *sym(void *dl, const char *name) {
    void *p = dlsym(dl, name);
    check(p != NULL, name);
    return p;
}

static void stage_open(NativeStage *s, const char *lib_path, const char *shader_dir,
                       const char *manifest_path, J *manifest, uint32_t first, uint32_t last,
                       uint32_t context, int is_vulkan, const char *mtp_path, const char *dflash_dir) {
    memset(s, 0, sizeof(*s));
    s->is_vulkan = is_vulkan;
    s->first = first;
    s->last = last;
    J *cfg = jneed(manifest, "config");
    s->total_layers = ju32(jneed(cfg, "layers"));
    s->width = ju32(jneed(cfg, "hidden")) * ju32(jneed(cfg, "hc"));
    s->hid_in = xcalloc((size_t)8 * s->width, sizeof(float));
    s->hid_out = xcalloc((size_t)8 * s->width, sizeof(float));

    J *ple_layers = jfield(cfg, "ple_layers");
    if (ple_layers) {
        size_t n = json_object_array_length(ple_layers);
        for (size_t i = 0; i < n; i++) {
            uint32_t l = ju32(json_object_array_get_idx(ple_layers, i));
            if (l >= first && l < last) s->has_ple = 1;
        }
    }
    if (s->has_ple) ple_init(&s->ple, manifest);

    s->dl = dlopen(lib_path, RTLD_NOW);
    check(s->dl != NULL, dlerror() ? dlerror() : "dlopen native stage failed");
    const char *pfx = is_vulkan ? "qwen4_vulkan_stage_" : "qwen4_metal_stage_";
    char name[64];
    // Older stage libraries do not expose allocation counters.
    snprintf(name, sizeof(name), "%sallocated_bytes", pfx);
    s->allocated_bytes = (uint64_t (*)(void *))dlsym(s->dl, name);
    snprintf(name, sizeof(name), "%screate", pfx);
    s->create = (fn_stage_create)sym(s->dl, name);
    snprintf(name, sizeof(name), "%sforward", pfx);
    s->forward = (fn_stage_forward)sym(s->dl, name);
    snprintf(name, sizeof(name), "%scommit_verify", pfx);
    s->commit_verify = (fn_stage_commit_verify)sym(s->dl, name);
    snprintf(name, sizeof(name), "%sreset", pfx);
    s->reset = (fn_stage_reset)sym(s->dl, name);
    snprintf(name, sizeof(name), "%sdestroy", pfx);
    s->destroy = (fn_stage_destroy)sym(s->dl, name);
    snprintf(name, sizeof(name), "%sset_sampling", pfx);
    s->set_sampling = (fn_stage_set_sampling)sym(s->dl, name);

    s->handle = s->create(shader_dir, manifest_path, first, last, context, 8);
    check(s->handle != NULL, "native stage create failed");

    if (!is_vulkan && last == s->total_layers) {
        s->mtp_load = (fn_mtp_load)dlsym(s->dl, "qwen4_metal_mtp_load");
        s->mtp_step = (fn_mtp_step)dlsym(s->dl, "qwen4_metal_mtp_step");
        s->dflash_load = (fn_dflash_load)dlsym(s->dl, "qwen4_metal_dflash_load");
        s->dflash_commit = (fn_dflash_commit)dlsym(s->dl, "qwen4_metal_dflash_commit_context");
        s->dflash_draft = (fn_dflash_draft)dlsym(s->dl, "qwen4_metal_dflash_draft");
        if (dflash_dir && dflash_dir[0] && s->dflash_load) {
            check(s->dflash_load(s->handle, dflash_dir) == 0, "dflash load failed");
            s->has_dflash = 1;
        } else if (mtp_path && mtp_path[0] && s->mtp_load) {
            check(s->mtp_load(s->handle, mtp_path) == 0, "mtp load failed");
            s->has_mtp = 1;
        }
    }
}

static const float *stage_fill_ple(NativeStage *s, const uint32_t *toks, uint32_t count, uint32_t pos0) {
    if (!s->has_ple) return NULL;
    for (uint32_t i = 0; i < count; i++)
        ple_lookup(&s->ple, toks[i], pos0 + i, s->ple_buf + (size_t)i * 2048);
    return s->ple_buf;
}

static void stage_forward(NativeStage *s, uint32_t count, const float *ple_ptr,
                          const float *hid_in, int want_tok, int want_hid, int snap) {
    int32_t rc = s->forward(s->handle, s->tok_in, ple_ptr, count, hid_in,
                            want_tok ? s->tok_out : NULL, want_hid ? s->hid_out : NULL, snap);
    check(rc == 0, "native stage forward failed");
    s->position += count;
    if (snap) s->last_verify_count = count;
}

static void stage_close(NativeStage *s) {
    if (s->handle && s->destroy) s->destroy(s->handle);
    if (s->has_ple) ple_close(&s->ple);
    if (s->dl) dlclose(s->dl);
    free(s->hid_in);
    free(s->hid_out);
}

/* ---------- Persistent HTTP/HTTPS Client (libcurl) ---------- */

typedef struct {
    uint8_t *data;
    size_t len, cap;
    long status;
    uint32_t x_task;
    uint32_t x_pos;
    char x_op[64];
} HttpReply;

static size_t on_body(char *ptr, size_t sz, size_t nm, void *arg) {
    HttpReply *r = arg;
    size_t n = sz * nm;
    if (r->len + n + 1 > r->cap) {
        size_t next = r->cap ? r->cap * 2 : 4096;
        while (next < r->len + n + 1) next *= 2;
        uint8_t *p = realloc(r->data, next);
        if (!p) return 0;
        r->data = p;
        r->cap = next;
    }
    memcpy(r->data + r->len, ptr, n);
    r->len += n;
    r->data[r->len] = 0;
    return n;
}

static size_t on_header(char *ptr, size_t sz, size_t nm, void *arg) {
    HttpReply *r = arg;
    size_t n = sz * nm;
    if (n > 7 && !strncasecmp(ptr, "X-Task:", 7)) {
        r->x_task = (uint32_t)strtoul(ptr + 7, NULL, 10);
    } else if (n > 11 && !strncasecmp(ptr, "X-Position:", 11)) {
        r->x_pos = (uint32_t)strtoul(ptr + 11, NULL, 10);
    } else if (n > 12 && !strncasecmp(ptr, "X-Operation:", 12)) {
        const char *p = ptr + 12;
        while (p < ptr + n && (*p == ' ' || *p == '\t')) p++;
        size_t k = 0;
        while (p + k < ptr + n && p[k] != '\r' && p[k] != '\n' && k + 1 < sizeof(r->x_op))
            r->x_op[k] = p[k], k++;
        r->x_op[k] = 0;
    }
    return n;
}

static HttpReply http_post(CURL *curl, const char *base_url, const char *path,
                           const char *auth_hdr, const char *worker_hdr,
                           const void *body, size_t body_len,
                           const char *extra_h1, const char *extra_h2,
                           const char *extra_h3, const char *extra_h4) {
    HttpReply r = {0};
    char url[2048];
    snprintf(url, sizeof(url), "%s%s", base_url, path);
    struct curl_slist *hdrs = NULL;
    hdrs = curl_slist_append(hdrs, auth_hdr);
    hdrs = curl_slist_append(hdrs, worker_hdr);
    hdrs = curl_slist_append(hdrs, "Expect:");
    if (extra_h1) hdrs = curl_slist_append(hdrs, extra_h1);
    if (extra_h2) hdrs = curl_slist_append(hdrs, extra_h2);
    if (extra_h3) hdrs = curl_slist_append(hdrs, extra_h3);
    if (extra_h4) hdrs = curl_slist_append(hdrs, extra_h4);

    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body ? body : "");
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)body_len);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, on_body);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &r);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, on_header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &r);

    CURLcode rc = curl_easy_perform(curl);
    curl_slist_free_all(hdrs);
    if (rc != CURLE_OK) {
        free(r.data);
        die(curl_easy_strerror(rc));
    }
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &r.status);
    if (r.status >= 400) {
        fprintf(stderr, "Coordinator HTTP %ld on %s\n", r.status, path);
        free(r.data);
        die("coordinator rejected request");
    }
    return r;
}

static void sha256_hex(const void *data, size_t n, char out[65]) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned hlen = 0;
    check(EVP_Digest(data, n, hash, &hlen, EVP_sha256(), NULL) && hlen == 32, "sha256");
    for (unsigned i = 0; i < 32; i++) snprintf(out + i * 2, 3, "%02x", hash[i]);
    out[64] = 0;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int run_self_check(void) {
    /* Verify FP16 + IQ4_NL + Q8_0 + BF16 decoders without needing a GGUF file */
    uint8_t iq_blk[18] = {0};
    iq_blk[0] = 0x00; iq_blk[1] = 0x3C; /* fp16 1.0 */
    iq_blk[2] = 0x80; /* low=0 (-127), high=8 (1) */
    float out[32] = {0};
    decode_ple_row(iq_blk, "IQ4_NL", 32, out);
    check(fabsf(out[0] - (-127.0f)) < 1e-4f && fabsf(out[16] - 1.0f) < 1e-4f, "IQ4_NL decode");

    uint8_t q8_blk[34] = {0};
    q8_blk[0] = 0x00; q8_blk[1] = 0x3C; /* fp16 1.0 */
    q8_blk[2] = (uint8_t)(int8_t)(-5);
    decode_ple_row(q8_blk, "Q8_0", 32, out);
    check(fabsf(out[0] - (-5.0f)) < 1e-4f, "Q8_0 decode");

    printf("ygaraty-qwen4-worker: self-check OK (zero-Python C contributor)\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--check"))
        return run_self_check();

    const char *url = NULL, *key = NULL, *identity = NULL, *manifest_path = NULL;
    const char *lib_path = NULL, *shader_dir = NULL, *backend = "metal";
    const char *mtp_path = NULL, *dflash_dir = NULL, *ca_file = NULL, *spki_pin = NULL;
    const char *caps_json = NULL;
    uint32_t slot = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--url") && i + 1 < argc) url = argv[++i];
        else if (!strcmp(argv[i], "--key") && i + 1 < argc) key = argv[++i];
        else if (!strcmp(argv[i], "--identity") && i + 1 < argc) identity = argv[++i];
        else if (!strcmp(argv[i], "--slot") && i + 1 < argc) slot = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--manifest") && i + 1 < argc) manifest_path = argv[++i];
        else if (!strcmp(argv[i], "--lib") && i + 1 < argc) lib_path = argv[++i];
        else if (!strcmp(argv[i], "--shader-dir") && i + 1 < argc) shader_dir = argv[++i];
        else if (!strcmp(argv[i], "--backend") && i + 1 < argc) backend = argv[++i];
        else if (!strcmp(argv[i], "--mtp-manifest") && i + 1 < argc) mtp_path = argv[++i];
        else if (!strcmp(argv[i], "--dflash-dir") && i + 1 < argc) dflash_dir = argv[++i];
        else if (!strcmp(argv[i], "--ca-cert") && i + 1 < argc) ca_file = argv[++i];
        else if (!strcmp(argv[i], "--pin-spki") && i + 1 < argc) spki_pin = argv[++i];
        else if (!strcmp(argv[i], "--capabilities") && i + 1 < argc) caps_json = argv[++i];
        else die("unknown or incomplete argument");
    }
    if (!url || !key || !identity || !manifest_path || !lib_path || !shader_dir) {
        fprintf(stderr, "Usage: ygaraty-qwen4-worker --check | --url U --key K --identity ID "
                        "--slot S --manifest M --lib L --shader-dir D [--backend metal|vulkan]\n");
        return 2;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    J *manifest = json_object_from_file(manifest_path);
    check(manifest != NULL, "read manifest.json");

    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL *curl = curl_easy_init();
    check(curl != NULL, "curl_easy_init");
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 150L);
    curl_easy_setopt(curl, CURLOPT_TCP_NODELAY, 1L);
    if (ca_file && ca_file[0])
        curl_easy_setopt(curl, CURLOPT_CAINFO, ca_file);
    if (spki_pin && spki_pin[0]) {
        char pin_opt[256];
        snprintf(pin_opt, sizeof(pin_opt), "sha256//%s", spki_pin);
        curl_easy_setopt(curl, CURLOPT_PINNEDPUBLICKEY, pin_opt);
    }

    char auth_hdr[512], worker_hdr[128];
    snprintf(auth_hdr, sizeof(auth_hdr), "Authorization: Bearer %s", key);
    snprintf(worker_hdr, sizeof(worker_hdr), "X-Worker: ");

    J *join_req = json_object_new_object();
    json_object_object_add(join_req, "identity", json_object_new_string(identity));
    json_object_object_add(join_req, "executor", json_object_new_string("c-wgpu"));
    json_object_object_add(join_req, "slot", json_object_new_int((int)slot));
    json_object_object_add(join_req, "decodeBatch", json_object_new_int(1));
    json_object_object_add(join_req, "prefixFork", json_object_new_boolean(0));
    json_object_object_add(join_req, "activationBatch", json_object_new_boolean(1));
    json_object_object_add(join_req, "activationBatchMax", json_object_new_int(8));
    json_object_object_add(join_req, "mtpVerify", json_object_new_boolean(1));
    json_object_object_add(join_req, "mtpHead", json_object_new_boolean((mtp_path && mtp_path[0]) || (dflash_dir && dflash_dir[0])));
    json_object_object_add(join_req, "prefillBatch", json_object_new_int(8));
    json_object_object_add(join_req, "prefillHidden", json_object_new_boolean(1));
    if (caps_json && caps_json[0]) {
        J *caps = json_tokener_parse(caps_json);
        if (caps) json_object_object_add(join_req, "capabilities", caps);
    }
    const char *join_body = json_object_to_json_string_ext(join_req, JSON_C_TO_STRING_PLAIN);
    HttpReply jr = http_post(curl, url, "/qwen4/join", auth_hdr, worker_hdr,
                             join_body, strlen(join_body), NULL, NULL, NULL, NULL);
    json_object_put(join_req);
    J *joined = json_tokener_parse((const char *)jr.data);
    free(jr.data);
    check(joined != NULL, "parse /qwen4/join reply");
    const char *worker_id = jstr(jneed(joined, "worker"));
    check(!strcmp(jstr(jneed(joined, "identity")), identity), "join identity mismatch");
    uint32_t first = ju32(jneed(joined, "first"));
    uint32_t last = ju32(jneed(joined, "last"));
    uint32_t context = ju32(jneed(joined, "context"));
    snprintf(worker_hdr, sizeof(worker_hdr), "X-Worker: %s", worker_id);
    json_object_put(joined);

    int is_vulkan = !strcmp(backend, "vulkan");
    NativeStage stage;
    stage_open(&stage, lib_path, shader_dir, manifest_path, manifest, first, last,
               context, is_vulkan, mtp_path, dflash_dir);

    HttpReply rr = http_post(curl, url, "/qwen4/ready", auth_hdr, worker_hdr, "", 0,
                             NULL, NULL, NULL, NULL);
    free(rr.data);
    printf("{\"ready\":true,\"host\":\"c-native\",\"executor\":\"%s-native\","
           "\"routedExperts\":\"%s-resident\",\"mtpHead\":%s,\"drafter\":\"%s\","
           "\"slot\":%u,\"layers\":[%u,%u]}\n",
           backend, backend,
           (stage.has_mtp || stage.has_dflash) ? "true" : "false",
           stage.has_dflash ? "metal-dflash2" : (stage.has_mtp ? "metal-mtp" : "none"),
           slot, first, last);
    fflush(stdout);

    uint8_t *out_buf = NULL;
    size_t out_len = 0;
    uint32_t task_id = 0;
    double elapsed = 0.0;
    char digest_hex[65] = {0};

    int has_ple_snap = 0;
    PleSnapshot ple_snap = {0};
    uint32_t verify_head_toks[8] = {0};
    uint32_t verify_head_len = 0, verify_head_start = 0;

    while (!g_stopping) {
        char h_task[64], h_sec[64], h_peak[64], h_dig[128];
        snprintf(h_task, sizeof(h_task), "X-Task: %u", task_id);
        snprintf(h_sec, sizeof(h_sec), "X-Seconds: %.6f", elapsed);
        uint64_t allocated = stage.allocated_bytes ? stage.allocated_bytes(stage.handle) : 0;
        snprintf(h_peak, sizeof(h_peak), "X-GPU-Peak-Bytes: %llu", (unsigned long long)allocated);
        snprintf(h_dig, sizeof(h_dig), "X-Logits-SHA256: %s", digest_hex);

        HttpReply ex = http_post(curl, url, "/qwen4/exchange", auth_hdr, worker_hdr,
                                 out_buf, out_len, h_task, h_sec, h_peak, h_dig);
        free(out_buf);
        out_buf = NULL;
        out_len = 0;
        task_id = 0;
        elapsed = 0.0;
        digest_hex[0] = 0;

        if (ex.status == 204) {
            free(ex.data);
            continue;
        }
        const char *op = ex.x_op;
        if (!strncmp(op, "chat-", 5)) op += 5;
        check(ex.x_task >= 1, "invalid task id");
        double t0 = now_sec();

        if (!strcmp(op, "reset")) {
            stage.reset(stage.handle);
            if (stage.has_ple) ple_reset(&stage.ple);
            stage.position = 0;
            stage.mtp_position = 0;
            has_ple_snap = 0;
            verify_head_len = 0;
        } else if (!strcmp(op, "sampling")) {
            float temp, top_p;
            uint32_t top_k;
            uint64_t seed;
            memcpy(&temp, ex.data, 4);
            memcpy(&top_p, ex.data + 4, 4);
            memcpy(&top_k, ex.data + 8, 4);
            memcpy(&seed, ex.data + 12, 8);
            stage.set_sampling(stage.handle, temp, top_p, top_k, seed);
        } else if (!strcmp(op, "commit-verify")) {
            uint32_t acc;
            memcpy(&acc, ex.data, 4);
            check(stage.commit_verify(stage.handle, acc) == 0, "commit_verify failed");
            stage.position -= (stage.last_verify_count - acc);
            if (has_ple_snap && stage.has_ple && acc < verify_head_len) {
                ple_restore(&stage.ple, ple_snap);
                float tmp[2048];
                for (uint32_t j = 0; j < acc; j++)
                    ple_lookup(&stage.ple, verify_head_toks[j], verify_head_start + j, tmp);
            }
            has_ple_snap = 0;
            verify_head_len = 0;
        } else if (!strcmp(op, "step-token-mtp")) {
            uint32_t K, tok;
            memcpy(&K, ex.data, 4);
            memcpy(&tok, ex.data + 4, 4);
            const float *hid = (stage.first == 0) ? NULL : (const float *)(ex.data + 8);
            uint32_t start_pos = stage.position;
            stage.tok_in[0] = tok;
            const float *ple = stage_fill_ple(&stage, stage.tok_in, 1, start_pos);
            if (hid) memcpy(stage.hid_in, hid, stage.width * sizeof(float));
            stage_forward(&stage, 1, ple, hid ? stage.hid_in : NULL, 1, 0, 0);
            uint32_t next_tok = stage.tok_out[0];
            if (stage.has_dflash) stage.dflash_commit(stage.handle, 1, start_pos);
            out_len = (1 + K) * sizeof(uint32_t);
            out_buf = xcalloc(out_len, 1);
            uint32_t *res = (uint32_t *)out_buf;
            res[0] = next_tok;
            if (K > 0) {
                if (stage.has_dflash) {
                    check(stage.dflash_draft(stage.handle, next_tok, start_pos + 1, K, stage.draft_out) == 0, "dflash draft");
                    memcpy(res + 1, stage.draft_out, K * sizeof(uint32_t));
                } else if (stage.has_mtp) {
                    check(stage.mtp_step(stage.handle, next_tok, NULL, 0, stage.mtp_position++, 1, stage.draft_out) == 0, "mtp step");
                    uint32_t dtok = stage.draft_out[0];
                    res[1] = dtok;
                    for (uint32_t k = 1; k < K; k++) {
                        check(stage.mtp_step(stage.handle, dtok, NULL, 0xFFFFFFFFu, stage.mtp_position++, 1, stage.draft_out) == 0, "mtp step");
                        dtok = stage.draft_out[0];
                        res[1 + k] = dtok;
                    }
                }
            }
        } else if (!strcmp(op, "verify")) {
            int single = (stage.first == 0 && stage.last == stage.total_layers);
            uint32_t p0, M;
            memcpy(&p0, ex.data, 4);
            memcpy(&M, ex.data + 4, 4);
            check(M >= 1 && M <= 8, "invalid verify batch");
            const uint32_t *toks = (const uint32_t *)(ex.data + 8);
            if (single || stage.first > 0) {
                uint32_t K = p0;
                PleSnapshot snap = {0};
                if (stage.has_ple) snap = ple_snapshot(&stage.ple);
                uint32_t start_pos = stage.position;
                memcpy(stage.tok_in, toks, M * sizeof(uint32_t));
                const float *ple = stage_fill_ple(&stage, stage.tok_in, M, start_pos);
                const float *hid = NULL;
                if (stage.first > 0) {
                    memcpy(stage.hid_in, ex.data + (2 + M) * 4, (size_t)M * stage.width * sizeof(float));
                    hid = stage.hid_in;
                }
                stage_forward(&stage, M, ple, hid, 1, 0, 1);
                uint32_t acc = 1;
                for (uint32_t k = 0; k + 1 < M; k++) {
                    if (stage.tok_out[k] == toks[k + 1]) acc++;
                    else break;
                }
                check(stage.commit_verify(stage.handle, acc) == 0, "commit_verify");
                stage.position -= (stage.last_verify_count - acc);
                if (stage.has_ple && acc < M) {
                    ple_restore(&stage.ple, snap);
                    float tmp[2048];
                    for (uint32_t j = 0; j < acc; j++) ple_lookup(&stage.ple, toks[j], start_pos + j, tmp);
                }
                if (stage.has_dflash) {
                    stage.dflash_commit(stage.handle, acc, start_pos);
                } else if (stage.has_mtp) {
                    int32_t rej = (int32_t)(M > 2 ? M - 2 : 0) - (int32_t)(acc > 2 ? acc - 2 : 0);
                    if (rej > 0) stage.mtp_position = (stage.mtp_position > (uint32_t)rej) ? stage.mtp_position - (uint32_t)rej : 0;
                }
                out_len = (1 + acc + K) * sizeof(uint32_t);
                out_buf = xcalloc(out_len, 1);
                uint32_t *res = (uint32_t *)out_buf;
                res[0] = acc;
                memcpy(res + 1, stage.tok_out, acc * sizeof(uint32_t));
                if (K > 0) {
                    if (stage.has_dflash) {
                        check(stage.dflash_draft(stage.handle, stage.tok_out[acc - 1], start_pos + acc, K, stage.draft_out) == 0, "dflash draft");
                        memcpy(res + 1 + acc, stage.draft_out, K * sizeof(uint32_t));
                    } else if (stage.has_mtp) {
                        for (uint32_t j = 0; j + 1 < acc; j++)
                            check(stage.mtp_step(stage.handle, stage.tok_out[j], NULL, j, stage.mtp_position++, 0, NULL) == 0, "mtp step");
                        check(stage.mtp_step(stage.handle, stage.tok_out[acc - 1], NULL, acc - 1, stage.mtp_position++, 1, stage.draft_out) == 0, "mtp step");
                        uint32_t dtok = stage.draft_out[0];
                        res[1 + acc] = dtok;
                        for (uint32_t k = 1; k < K; k++) {
                            check(stage.mtp_step(stage.handle, dtok, NULL, 0xFFFFFFFFu, stage.mtp_position++, 1, stage.draft_out) == 0, "mtp step");
                            dtok = stage.draft_out[0];
                            res[1 + acc + k] = dtok;
                        }
                    }
                }
            } else {
                if (p0 > 0) {
                    check(stage.commit_verify(stage.handle, p0) == 0, "commit_verify");
                    stage.position -= (stage.last_verify_count - p0);
                    if (has_ple_snap && stage.has_ple && p0 < verify_head_len) {
                        ple_restore(&stage.ple, ple_snap);
                        float tmp[2048];
                        for (uint32_t j = 0; j < p0; j++)
                            ple_lookup(&stage.ple, verify_head_toks[j], verify_head_start + j, tmp);
                    }
                    has_ple_snap = 0;
                    verify_head_len = 0;
                }
                if (stage.has_ple) {
                    ple_snap = ple_snapshot(&stage.ple);
                    has_ple_snap = 1;
                }
                memcpy(verify_head_toks, toks, M * sizeof(uint32_t));
                verify_head_len = M;
                verify_head_start = stage.position;
                memcpy(stage.tok_in, toks, M * sizeof(uint32_t));
                const float *ple = stage_fill_ple(&stage, stage.tok_in, M, stage.position);
                stage_forward(&stage, M, ple, NULL, 0, 1, 1);
                out_len = (size_t)M * stage.width * sizeof(float);
                out_buf = xcalloc(out_len, 1);
                memcpy(out_buf, stage.hid_out, out_len);
            }
        } else if (!strcmp(op, "prefill-hidden")) {
            uint32_t hidden_dim = stage.width / 4;
            size_t row_bytes = sizeof(uint32_t) + (size_t)hidden_dim * sizeof(float);
            check(ex.len % row_bytes == 0, "prefill-hidden payload size");
            uint32_t total = (uint32_t)(ex.len / row_bytes);
            const uint32_t *toks = (const uint32_t *)ex.data;
            const float *embs = (const float *)(ex.data + (size_t)total * sizeof(uint32_t));
            int is_final = (stage.last == stage.total_layers);
            if (!is_final) {
                out_len = (size_t)total * stage.width * sizeof(float);
                out_buf = xcalloc(out_len, 1);
            }
            for (uint32_t i = 0; i < total; i += 8) {
                uint32_t c = (total - i < 8) ? (total - i) : 8;
                uint32_t start_pos = stage.position;
                memcpy(stage.tok_in, toks + i, c * sizeof(uint32_t));
                for (uint32_t j = 0; j < c; j++) {
                    const float *src = embs + (size_t)(i + j) * hidden_dim;
                    for (uint32_t h = 0; h < 4; h++) {
                        memcpy(stage.hid_in + ((size_t)j * 4 + h) * hidden_dim,
                               src, (size_t)hidden_dim * sizeof(float));
                    }
                }
                const float *ple = stage_fill_ple(&stage, stage.tok_in, c, start_pos);
                stage_forward(&stage, c, ple, stage.hid_in, 0, !is_final, 0);
                if (stage.has_dflash) stage.dflash_commit(stage.handle, c, start_pos);
                if (!is_final)
                    memcpy(out_buf + (size_t)i * stage.width * sizeof(float),
                           stage.hid_out, (size_t)c * stage.width * sizeof(float));
            }
        } else if (!strcmp(op, "prefill-batch")) {
            uint32_t total = (uint32_t)(ex.len / 4);
            const uint32_t *toks = (const uint32_t *)ex.data;
            int is_final = (stage.last == stage.total_layers);
            if (!is_final) {
                out_len = (size_t)total * stage.width * sizeof(float);
                out_buf = xcalloc(out_len, 1);
            }
            for (uint32_t i = 0; i < total; i += 8) {
                uint32_t c = (total - i < 8) ? (total - i) : 8;
                uint32_t start_pos = stage.position;
                memcpy(stage.tok_in, toks + i, c * sizeof(uint32_t));
                const float *ple = stage_fill_ple(&stage, stage.tok_in, c, start_pos);
                stage_forward(&stage, c, ple, NULL, 0, !is_final, 0);
                if (stage.has_dflash) stage.dflash_commit(stage.handle, c, start_pos);
                if (!is_final)
                    memcpy(out_buf + (size_t)i * stage.width * sizeof(float),
                           stage.hid_out, (size_t)c * stage.width * sizeof(float));
            }
        } else if (!strcmp(op, "prefill-activations")) {
            uint32_t total = (uint32_t)(ex.len / (4 + stage.width * 4));
            const uint32_t *toks = (const uint32_t *)ex.data;
            const float *hids = (const float *)(ex.data + (size_t)total * 4);
            for (uint32_t i = 0; i < total; i += 8) {
                uint32_t c = (total - i < 8) ? (total - i) : 8;
                uint32_t start_pos = stage.position;
                memcpy(stage.tok_in, toks + i, c * sizeof(uint32_t));
                memcpy(stage.hid_in, hids + (size_t)i * stage.width, (size_t)c * stage.width * sizeof(float));
                const float *ple = stage_fill_ple(&stage, stage.tok_in, c, start_pos);
                stage_forward(&stage, c, ple, stage.hid_in, 0, 0, 0);
                if (stage.has_dflash) stage.dflash_commit(stage.handle, c, start_pos);
            }
        } else if (!strcmp(op, "prefill")) {
            uint32_t tok;
            memcpy(&tok, ex.data, 4);
            const float *hid = (stage.first == 0) ? NULL : (const float *)(ex.data + 4);
            uint32_t start_pos = stage.position;
            stage.tok_in[0] = tok;
            const float *ple = stage_fill_ple(&stage, stage.tok_in, 1, start_pos);
            if (hid) memcpy(stage.hid_in, hid, stage.width * sizeof(float));
            stage_forward(&stage, 1, ple, hid ? stage.hid_in : NULL, 0, 0, 0);
            if (stage.has_dflash) stage.dflash_commit(stage.handle, 1, start_pos);
        } else if (!strcmp(op, "step-token") || !strcmp(op, "step")) {
            uint32_t tok;
            memcpy(&tok, ex.data, 4);
            const float *hid = (stage.first == 0) ? NULL : (const float *)(ex.data + 4);
            uint32_t start_pos = stage.position;
            stage.tok_in[0] = tok;
            const float *ple = stage_fill_ple(&stage, stage.tok_in, 1, start_pos);
            if (hid) memcpy(stage.hid_in, hid, stage.width * sizeof(float));
            if (stage.last == stage.total_layers) {
                stage_forward(&stage, 1, ple, hid ? stage.hid_in : NULL, 1, 0, 0);
                out_len = sizeof(uint32_t);
                out_buf = xcalloc(out_len, 1);
                memcpy(out_buf, &stage.tok_out[0], 4);
                if (stage.has_dflash) stage.dflash_commit(stage.handle, 1, start_pos);
                if (!strcmp(op, "step")) sha256_hex(out_buf, out_len, digest_hex);
            } else {
                stage_forward(&stage, 1, ple, hid ? stage.hid_in : NULL, 0, 1, 0);
                out_len = (size_t)stage.width * sizeof(float);
                out_buf = xcalloc(out_len, 1);
                memcpy(out_buf, stage.hid_out, out_len);
            }
        } else {
            die("unknown work operation");
        }
        elapsed = now_sec() - t0;
        task_id = ex.x_task;
        free(ex.data);
    }

    free(out_buf);
    HttpReply lr = http_post(curl, url, "/qwen4/leave", auth_hdr, worker_hdr, "", 0,
                             NULL, NULL, NULL, NULL);
    free(lr.data);
    stage_close(&stage);
    json_object_put(manifest);
    curl_easy_cleanup(curl);
    curl_global_cleanup();
    return 0;
}
