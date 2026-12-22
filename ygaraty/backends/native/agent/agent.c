#define _GNU_SOURCE
// A single-slot contributor for one assigned stage. The image is a local compiler artifact.
#include <ctype.h>
#include <curl/curl.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <math.h>
#include <openssl/evp.h>
#include <signal.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "../qwen4_sampler.h"

typedef struct json_object J;
typedef struct {
    unsigned char *data;
    size_t n, limit;
    char kind[32];
    J *meta;
    long status;
    int retry_after;
} Reply;
static char adapter_name[256];
static J *image;
static char origin[2048], worker[128];
static CURL *http, *forward_http;
static struct curl_slist *headers;
static uint64_t allocated, downloaded, cached_bytes, budget;
static uint32_t position, sequence, epoch;
static time_t beat;
static int local_feedback, batch_feedback_copy;
static J *stop_ids;
static uint32_t default_generate_limit;
static uint32_t first_layer, last_layer, model_layers, hidden_row_bytes;
static const char *gguf_dir;
static const char *draft_image_file;
static Qwen4Sampler sampler_cfg = {0.0f, 1.0f, 0, 0};

static volatile sig_atomic_t stopping;
static void stop(int sig) {
    (void)sig;
    stopping = 1;
}
static void die(const char *why) {
    fprintf(stderr, "C agent: %s\n", why);
    exit(1);
}
static void check(int ok, const char *why) {
    if (!ok)
        die(why);
}
static J *field(J *v, const char *k) {
    J *out = NULL;
    json_object_object_get_ex(v, k, &out);
    return out;
}
static J *need(J *v, const char *k) {
    J *x = field(v, k);
    if (!x)
        die(k);
    return x;
}
static size_t count(J *a) {
    check(json_object_is_type(a, json_type_array), "expected array");
    return json_object_array_length(a);
}
static J *item(J *a, size_t i) {
    check(i < count(a), "index outside image");
    return json_object_array_get_idx(a, i);
}
static uint32_t num(J *v) {
    int64_t n = json_object_get_int64(v);
    check(json_object_is_type(v, json_type_int) && n >= 0 && n <= UINT32_MAX, "expected u32");
    return (uint32_t)n;
}
static uint32_t number(J *v, const char *k) { return num(need(v, k)); }
static uint64_t number64(J *v, const char *k) {
    J *x = need(v, k);
    int64_t n = json_object_get_int64(x);
    check(json_object_is_type(x, json_type_int) && n >= 0, "expected u64");
    return (uint64_t)n;
}
static const char *str(J *v) {
    check(json_object_is_type(v, json_type_string), "expected string");
    return json_object_get_string(v);
}
static const char *json(J *v) { return json_object_to_json_string_ext(v, JSON_C_TO_STRING_PLAIN); }
static void *array(size_t n, size_t unit) {
    void *p = calloc(n ? n : 1, unit);
    if (!p)
        die("allocation");
    return p;
}
static void release(Reply *r) {
    free(r->data);
    json_object_put(r->meta);
}
static size_t body(char *ptr, size_t size, size_t n, void *arg) {
    Reply *r = arg;
    size_t len = size * n;
    if (len > r->limit - r->n)
        return 0;
    void *p = realloc(r->data, r->n + len + 1);
    if (!p)
        return 0;
    r->data = p;
    memcpy(r->data + r->n, ptr, len);
    r->n += len;
    r->data[r->n] = 0;
    return len;
}
static size_t header(char *ptr, size_t size, size_t n, void *arg) {
    Reply *r = arg;
    size_t len = size * n;
    if (len >= 12 && !strncasecmp(ptr, "Retry-After:", 12))
        r->retry_after = 1;
    if (len > 7 && !strncasecmp(ptr, "X-Kind:", 7)) {
        size_t start = 7;
        while (start < len && ptr[start] == ' ')
            start++;
        size_t end = start;
        while (end < len && (isalpha((unsigned char)ptr[end]) || ptr[end] == '_'))
            end++;
        if (end - start >= sizeof(r->kind))
            return 0;
        memcpy(r->kind, ptr + start, end - start);
        r->kind[end - start] = 0;
    }
    if (len > 7 && !strncasecmp(ptr, "X-Meta:", 7)) {
        char *v = strndup(ptr + 7, len - 7);
        if (!v)
            return 0;
        json_object_put(r->meta);
        r->meta = json_tokener_parse(v);
        free(v);
        if (!r->meta)
            return 0;
    }
    return len;
}
static int force_fresh_connect;
static Reply request_with(CURL *handle, int *fresh_flag, const char *path, const void *post, size_t bytes, size_t limit) {
    Reply r = {.limit = limit};
    char *url = NULL;
    check(asprintf(&url, "%s%s", origin, path) > 0, "URL allocation");
    curl_easy_setopt(handle, CURLOPT_URL, url);
    curl_easy_setopt(handle, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(handle, CURLOPT_WRITEDATA, &r);
    curl_easy_setopt(handle, CURLOPT_HEADERDATA, &r);
    if (post) {
        curl_easy_setopt(handle, CURLOPT_POSTFIELDS, post);
        curl_easy_setopt(handle, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)bytes);
    } else {
        curl_easy_setopt(handle, CURLOPT_POSTFIELDS, NULL);
        curl_easy_setopt(handle, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)-1);
        curl_easy_setopt(handle, CURLOPT_HTTPGET, 1L);
    }
    int is_recv = !strncmp(path, "/api/recv/", 10);
    int is_hb = !strncmp(path, "/api/heartbeat/", 15);
    curl_easy_setopt(handle, CURLOPT_TIMEOUT, (is_recv || is_hb) ? 25L : 60L);
    CURLcode rc;
    // Numbered outputs and idempotent heartbeats can be replayed on transient transport drops.
    int numbered = !strncmp(path, "/api/send/", 10);
    int retryable = numbered || is_hb;
    for (unsigned attempt = 0; ; attempt++) {
        curl_easy_setopt(handle, CURLOPT_FRESH_CONNECT, (attempt > 0 || *fresh_flag) ? 1L : 0L);
        *fresh_flag = 0;
        rc = curl_easy_perform(handle);
        curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &r.status);
        int uncertain = rc == CURLE_GOT_NOTHING || rc == CURLE_RECV_ERROR ||
                        rc == CURLE_SEND_ERROR || rc == CURLE_PARTIAL_FILE ||
                        rc == CURLE_OPERATION_TIMEDOUT || rc == CURLE_COULDNT_CONNECT;
        if (is_recv && uncertain && r.n == 0 && !stopping) {
            release(&r);
            r = (Reply){.limit = limit, .status = 204};
            *fresh_flag = 1;
            free(url);
            return r;
        }
        if (!retryable || stopping || attempt >= 5 ||
            (!uncertain && !(rc == CURLE_OK && r.status == 429 && r.retry_after)))
            break;
        curl_off_t after = 0;
        curl_easy_getinfo(handle, CURLINFO_RETRY_AFTER, &after);
        if (after > 30) break;
        long ms = after > 0 ? (long)after * 1000 : 100L << attempt;
        release(&r);
        r = (Reply){.limit = limit};
        struct timespec delay = {.tv_sec = ms / 1000, .tv_nsec = (ms % 1000) * 1000000};
        nanosleep(&delay, NULL);
    }
    free(url);
    if (rc != CURLE_OK)
        die(curl_easy_strerror(rc));
    if (r.status < 200 || r.status >= 300) {
        fprintf(stderr, "Coordinator HTTP %ld\n", r.status);
        die("request rejected");
    }
    return r;
}
static Reply request(const char *path, const void *post, size_t bytes, size_t limit) {
    return request_with(http, &force_fresh_connect, path, post, bytes, limit);
}
static char *route(const char *verb) {
    char *p = NULL;
    check(asprintf(&p, "/api/%s/%s", verb, worker) > 0, "route");
    return p;
}
static J *api(const char *path, const char *payload) {
    Reply r = request(path, payload, strlen(payload), 16u << 20);
    J *v = r.data ? json_tokener_parse((char *)r.data) : NULL;
    release(&r);
    if (!v)
        die("invalid coordinator JSON");
    return v;
}
static J *post(const char *verb, const char *payload) {
    char *p = route(verb);
    J *v = api(p, payload);
    free(p);
    return v;
}
static void heartbeat(void) {
    if (worker[0] && time(NULL) - beat >= 8) {
        json_object_put(post("heartbeat", "{}"));
        beat = time(NULL);
    }
}
// A prompt can take longer than the contributor lease or the first-token timeout.
static void prefill_heartbeat(J *turn, size_t processed) {
    if (time(NULL) - beat < 8) return;
    if (!field(turn, "generation") || !field(turn, "conv") || !field(turn, "epoch")) {
        heartbeat();
        return;
    }
    J *message = json_object_new_object();
    J *progress = json_object_new_object();
    json_object_object_add(progress, "conv", json_object_new_int64(number(turn, "conv")));
    json_object_object_add(progress, "generation", json_object_new_int64(number(turn, "generation")));
    json_object_object_add(progress, "epoch", json_object_new_int64(number(turn, "epoch")));
    json_object_object_add(progress, "processed", json_object_new_int64(processed));
    json_object_object_add(message, "prefill", progress);
    json_object_put(post("heartbeat", json(message)));
    json_object_put(message);
    beat = time(NULL);
}
static int spaces_delivery;
static Reply fetch(const char *name, size_t limit) {
    char *escaped = curl_easy_escape(http, name, 0), *path = NULL;
    check(escaped && asprintf(&path, "/f/%s", escaped) > 0, "file URL");
    Reply r = request(path, NULL, 0, limit);
    free(path);
    curl_free(escaped);
    return r;
}
#ifndef YGARATY_DIRECT_METAL
static Reply fetch_piece(const char *name, size_t limit) {
    if (!spaces_delivery)
        return fetch(name, limit);
    char *escaped = curl_easy_escape(http, name, 0), *dpath = NULL;
    check(escaped && asprintf(&dpath, "/api/download/%s", escaped) > 0, "download URL");
    Reply dr = request(dpath, NULL, 0, 65536);
    free(dpath);
    curl_free(escaped);
    J *desc = dr.data ? json_tokener_parse((char *)dr.data) : NULL;
    release(&dr);
    check(desc != NULL, "invalid download descriptor");
    const char *url = str(need(desc, "url"));
    check(!strncmp(url, "https://", 8), "Spaces download requires HTTPS");
    CURL *ext = curl_easy_init();
    check(ext != NULL, "external curl initialization");
    Reply r = {.limit = limit};
    curl_easy_setopt(ext, CURLOPT_URL, url);
    curl_easy_setopt(ext, CURLOPT_WRITEFUNCTION, body);
    curl_easy_setopt(ext, CURLOPT_WRITEDATA, &r);
    curl_easy_setopt(ext, CURLOPT_TIMEOUT, 300L);
    curl_easy_setopt(ext, CURLOPT_CONNECTTIMEOUT, 15L);
    CURLcode rc = curl_easy_perform(ext);
    curl_easy_getinfo(ext, CURLINFO_RESPONSE_CODE, &r.status);
    curl_easy_cleanup(ext);
    json_object_put(desc);
    if (rc != CURLE_OK)
        die(curl_easy_strerror(rc));
    check(r.status >= 200 && r.status < 300, "external piece download rejected");
    return r;
}
#endif
static void blob(const char *name, const void *bytes, size_t n) {
    char *p = NULL;
    check(asprintf(&p, "/api/blob/%s/%s", worker, name) > 0, "blob path");
    Reply r = request(p, bytes, n, 1u << 20);
    release(&r);
    free(p);
}
static void digest(const Reply *r, const char *want) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned n = 0;
    char hex[65];
    check(EVP_Digest(r->data, r->n, hash, &n, EVP_sha256(), NULL) && n == 32, "SHA-256");
    for (unsigned i = 0; i < n; i++)
        snprintf(hex + 2 * i, 3, "%02x", hash[i]);
    check(!strcmp(hex, want), "tensor digest mismatch");
}
#ifdef YGARATY_DIRECT_METAL
#include "metal_stage.inc"
static int has_verify_program(void) { return 0; }
static uint32_t verify_max_drafts(void) { return 0; }
static void verify_tokens_step(const uint32_t *ids, uint32_t n) { (void)ids; (void)n; }
static void verify_hidden_step(const void *d, uint32_t b, uint32_t n) { (void)d; (void)b; (void)n; }
static void read_verify_tokens(uint32_t *out, uint32_t n) { (void)out; (void)n; }
static void commit_verify_state(uint32_t k, uint32_t d) { (void)k; (void)d; }
static int draft_is_loaded(void) { return 0; }
static void draft_open_and_load(const char *f, uint32_t k) { (void)f; (void)k; }
static void draft_reset_state(void) {}
static void draft_prefill(const uint32_t *ids, uint32_t n) { (void)ids; (void)n; }
static void draft_feed_one(uint32_t t) { (void)t; }
static uint32_t draft_propose_neural(uint32_t t, uint32_t m, int (*sf)(uint32_t), uint32_t *o) {
    (void)t; (void)m; (void)sf; (void)o; return 0;
}
static void draft_commit_state(uint32_t k) { (void)k; }
static void draft_close_stage(void) {}
#elif defined(YGARATY_PACKED_METAL)
#include "metal_packed.inc"
#elif defined(YGARATY_VULKAN)
#include "vulkan_stage.inc"
#else
#include "wgpu_stage.inc"
#endif

// Zero-VRAM N-gram / suffix-lookup self-drafter (DO-25 fallback when no --draft-image is loaded).
static uint32_t *tok_history;
static size_t tok_hist_len, tok_hist_cap;
static uint32_t ngram_max_n = 4;

static void hist_clear(void) { tok_hist_len = 0; }

static void hist_append(const uint32_t *ids, size_t n) {
    if (tok_hist_len + n > tok_hist_cap) {
        size_t next = tok_hist_cap ? tok_hist_cap * 2 : 4096;
        while (next < tok_hist_len + n)
            next *= 2;
        uint32_t *p = realloc(tok_history, next * sizeof(uint32_t));
        check(p != NULL, "history grow");
        tok_history = p;
        tok_hist_cap = next;
    }
    memcpy(tok_history + tok_hist_len, ids, n * sizeof(uint32_t));
    tok_hist_len += n;
}

static uint32_t ngram_propose(uint32_t confirmed_tok, uint32_t max_m, uint32_t *out_drafts) {
    if (max_m == 0)
        return 0;
    // Append confirmed_tok temporarily to match against history suffix ending at confirmed_tok.
    hist_append(&confirmed_tok, 1);
    size_t end = tok_hist_len;
    uint32_t found = 0;
    size_t max_gram = ngram_max_n < (end > 1 ? end - 1 : 0) ? ngram_max_n : (end > 1 ? end - 1 : 0);
    for (size_t m = max_gram; m >= 2; --m) {
        for (size_t s = end - m; s > 0;) {
            --s;
            if (memcmp(tok_history + s, tok_history + (end - m), m * sizeof(uint32_t)) == 0) {
                size_t avail = (end - 1) - (s + m);
                found = avail < max_m ? (uint32_t)avail : max_m;
                for (uint32_t j = 0; j < found; ++j)
                    out_drafts[j] = tok_history[s + m + j];
                tok_hist_len--;
                return found;
            }
        }
    }
    tok_hist_len--;
    return 0;
}

static J *output_metadata(J *turn) {
    J *meta = json_object_new_object();
    json_object_object_add(meta, "conv", json_object_new_int(0));
    json_object_object_add(meta, "epoch", json_object_new_int64(epoch));
    const char *keys[] = {"turn", "generation", "chat_epoch", "chat_lease", "chat_turn"};
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        J *value = field(turn, keys[i]);
        if (value)
            json_object_object_add(meta, keys[i], json_object_get(value));
    }
    return meta;
}
static char *url_escape_str(const char *s) {
    static const char hex[] = "0123456789ABCDEF";
    size_t len = strlen(s);
    char *out = array(len * 3 + 1, 1);
    size_t o = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out[o++] = (char)c;
        } else {
            out[o++] = '%';
            out[o++] = hex[c >> 4];
            out[o++] = hex[c & 15];
        }
    }
    out[o] = 0;
    return out;
}
static char *build_send_path(const char *kind, J *meta) {
    uint32_t seq = __atomic_fetch_add(&sequence, 1u, __ATOMIC_RELAXED);
    char *escaped = url_escape_str(json(meta)), *path = NULL;
    check(escaped && asprintf(&path, "/api/send/%s?kind=%s&n=%u&meta=%s",
                              worker, kind, seq, escaped) > 0, "output path");
    free(escaped);
    return path;
}
static Reply send_output(const char *kind, J *meta, const void *data, size_t bytes) {
    char *path = build_send_path(kind, meta);
    Reply reply = request(path, data, bytes, 1u << 20);
    free(path);
    return reply;
}

#include "webrtc_peer.inc"

static void report_fed_token(uint32_t token, J *turn) {
    J *meta = output_metadata(turn);
    J *items = json_object_new_array();
    json_object_array_add(items, json_object_new_int64(token));
    json_object_object_add(meta, "items", items);
    Reply r = send_output("fed", meta, "", 0);
    json_object_put(meta);
    release(&r);
}

static int report_token(uint32_t token, J *turn, int direct) {
    if (!direct && webrtc_ctx.enabled && webrtc_ctx.num_stages > 1) {
        J *peer_meta = output_metadata(turn);
        json_object_object_add(peer_meta, "token", json_object_new_int64(token));
        uint64_t pseq = 0;
        int sent_direct = webrtc_try_send(0, "token", peer_meta, "", 0, 1, &pseq);
        json_object_put(peer_meta);

        J *coord_meta = output_metadata(turn);
        json_object_object_add(coord_meta, "token", json_object_new_int64(token));
        if (sent_direct)
            json_object_object_add(coord_meta, "direct", json_object_new_boolean(1));
        else if (pseq)
            json_object_object_add(coord_meta, "pseq", json_object_new_int64((int64_t)pseq));
        Reply r = send_output("token", coord_meta, "", 0);
        json_object_put(coord_meta);
        release(&r);
        return 0;
    }
    J *meta = output_metadata(turn);
    json_object_object_add(meta, "token", json_object_new_int64(token));
    if (direct) {
        json_object_object_add(meta, "direct", json_object_new_boolean(1));
        json_object_object_add(meta, "local_feedback", json_object_new_boolean(1));
    }
    Reply r = send_output("token", meta, "", 0);
    json_object_put(meta);
    int more = 0;
    if (direct) {
        J *reply = r.data ? json_tokener_parse((char *)r.data) : NULL;
        J *active = need(reply, "continue");
        check(json_object_is_type(active, json_type_boolean), "invalid local feedback acknowledgement");
        more = json_object_get_boolean(active);
        json_object_put(reply);
    }
    release(&r);
    return more;
}
// Pipeline edges keep FP32 activations and preserve the original chat lease.
// Intermediate prefill chunks stream asynchronously on a dedicated keep-alive CURL
// handle while the GPU computes the next chunk, overlapping network + downstream stage.
typedef struct {
    char *path;
    void *data;
    size_t bytes;
    int fresh;
} ForwardJob;
static pthread_t forward_thread;
static int forward_inflight;
static ForwardJob forward_job;

static void *run_forward_job(void *arg) {
    ForwardJob *job = arg;
    Reply reply = request_with(forward_http, &job->fresh, job->path, job->data, job->bytes, 1u << 20);
    release(&reply);
    free(job->data);
    free(job->path);
    job->data = NULL;
    job->path = NULL;
    return NULL;
}
static void flush_forward_hidden(void) {
    if (!forward_inflight)
        return;
    check(pthread_join(forward_thread, NULL) == 0, "finish async hidden forward");
    forward_inflight = 0;
}
static void forward_hidden_ex(uint32_t n, int emit, J *turn, int async_send) {
    flush_forward_hidden();
    size_t bytes = (size_t)n * hidden_row_bytes;
    void *data = hidden_output((uint32_t)bytes);
    J *meta = output_metadata(turn);
    json_object_object_add(meta, "tokens", json_object_new_int64(n));
    json_object_object_add(meta, "emit", json_object_new_boolean(emit));
    if (webrtc_ctx.enabled) {
        uint64_t pseq = 0;
        if (webrtc_try_send(webrtc_ctx.next_stage, "hidden", meta, data, bytes, 0, &pseq)) {
            json_object_put(meta);
            free(data);
            return;
        }
    }
    char *path = build_send_path("hidden", meta);
    json_object_put(meta);
    if (async_send && getenv("YGARATY_SYNC_FORWARD") == NULL) {
        forward_job.path = path;
        forward_job.data = data;
        forward_job.bytes = bytes;
        check(pthread_create(&forward_thread, NULL, run_forward_job, &forward_job) == 0,
              "start async hidden forward");
        forward_inflight = 1;
        return;
    }
    Reply reply = request_with(forward_http, &forward_job.fresh, path, data, bytes, 1u << 20);
    release(&reply);
    free(data);
    free(path);
}
static void report_tokens_batch(const uint32_t *tokens, size_t n_toks, J *turn) {
    check(n_toks >= 1, "empty token batch");
    if (n_toks == 1) {
        report_token(tokens[0], turn, 0);
        return;
    }
    J *items = json_object_new_array();
    for (size_t i = 0; i < n_toks; ++i) {
        J *it = json_object_new_object();
        json_object_object_add(it, "conv", json_object_new_int(0));
        json_object_object_add(it, "token", json_object_new_int64(tokens[i]));
        json_object_array_add(items, it);
    }
    if (webrtc_ctx.enabled && webrtc_ctx.num_stages > 1) {
        J *peer_meta = output_metadata(turn);
        json_object_object_add(peer_meta, "items", json_object_get(items));
        uint64_t pseq = 0;
        int sent_direct = webrtc_try_send(0, "tokens", peer_meta, "", 0, 1, &pseq);
        json_object_put(peer_meta);

        J *coord_meta = output_metadata(turn);
        json_object_object_add(coord_meta, "items", items);
        if (sent_direct)
            json_object_object_add(coord_meta, "direct", json_object_new_boolean(1));
        else if (pseq)
            json_object_object_add(coord_meta, "pseq", json_object_new_int64((int64_t)pseq));
        Reply r = send_output("tokens", coord_meta, "", 0);
        json_object_put(coord_meta);
        release(&r);
        return;
    }
    J *meta = output_metadata(turn);
    json_object_object_add(meta, "items", items);
    Reply r = send_output("tokens", meta, "", 0);
    json_object_put(meta);
    release(&r);
}

static void forward_hidden_spec(uint32_t n, const uint32_t *drafts, uint32_t m, J *turn) {
    flush_forward_hidden();
    size_t bytes = (size_t)n * hidden_row_bytes;
    void *data = hidden_output((uint32_t)bytes);
    J *meta = output_metadata(turn);
    json_object_object_add(meta, "tokens", json_object_new_int64(n));
    json_object_object_add(meta, "emit", json_object_new_boolean(1));
    J *d_arr = json_object_new_array();
    for (uint32_t i = 0; i < m; ++i)
        json_object_array_add(d_arr, json_object_new_int64(drafts[i]));
    json_object_object_add(meta, "drafts", d_arr);
    if (webrtc_ctx.enabled) {
        uint64_t pseq = 0;
        if (webrtc_try_send(webrtc_ctx.next_stage, "hidden", meta, data, bytes, 0, &pseq)) {
            json_object_put(meta);
            free(data);
            return;
        }
    }
    char *path = build_send_path("hidden", meta);
    json_object_put(meta);
    Reply reply = request_with(forward_http, &forward_job.fresh, path, data, bytes, 1u << 20);
    release(&reply);
    free(data);
    free(path);
}

static void forward_hidden(uint32_t n, int emit, J *turn) {
    forward_hidden_ex(n, emit, turn, 0);
}
static int is_stop(uint32_t token) {
    if (!stop_ids)
        return 0;
    for (size_t i = 0; i < count(stop_ids); i++)
        if (num(item(stop_ids, i)) == token)
            return 1;
    return 0;
}

static uint32_t propose_drafts(uint32_t confirmed_tok, uint32_t max_m, uint32_t *out_drafts) {
    if (max_m == 0)
        return 0;
    if (draft_is_loaded())
        return draft_propose_neural(confirmed_tok, max_m, is_stop, out_drafts);
    return ngram_propose(confirmed_tok, max_m, out_drafts);
}
// One outstanding report. Only its thread touches HTTP while the caller computes.
typedef struct {
    uint32_t token;
    J *turn;
    int active;
} TokenReport;

static void *send_token_report(void *data) {
    TokenReport *report = data;
    report->active = report_token(report->token, report->turn, 1);
    return NULL;
}

static int overlap_reports;
static int report_and_decode(uint32_t token, J *turn, int next) {
    if (!next || !overlap_reports)
        return report_token(token, turn, 1);
    if (async_feedback) {
        // This backend already enqueues GPU work without waiting for it.
        submit_step(NULL, 1, 1);
        return report_token(token, turn, 1);
    }
    TokenReport report = {.token = token, .turn = turn};
    pthread_t thread;
    check(pthread_create(&thread, NULL, send_token_report, &report) == 0, "start token report");
    submit_step(NULL, 1, 1);
    check(pthread_join(thread, NULL) == 0, "finish token report");
    return report.active;
}

static void local_turn(uint32_t token, J *turn) {
    uint32_t limit = number(turn, "limit"), copies = 0, cap = number(image, "capacity");
    check(limit > 0, "empty generation budget");
    if (has_verify_program() && (sampler_cfg.temperature <= 0.0f || sampler_cfg.top_k == 1)) {
        uint32_t emitted = 1, verify_passes = 0;
        int next = emitted < limit && !is_stop(token) && position < cap;
        int active = report_token(token, turn, 1);
        if (!active || !next) {
            check(!active, "coordinator and agent stop rules differ");
            printf("Local feedback (speculative): generated=%u passes=%u stop=%s\n",
                   emitted, verify_passes,
                   is_stop(token) ? "eos" : emitted == limit ? "limit" : "revoked");
            fflush(stdout);
            return;
        }
        while (!stopping && emitted < limit) {
            uint32_t rem_gen = limit - emitted - 1;
            uint32_t rem_ctx = (position + 1 < cap) ? (cap - position - 1) : 0;
            uint32_t room = rem_gen < rem_ctx ? rem_gen : rem_ctx;
            uint32_t max_m = verify_max_drafts();
            if (max_m > room)
                max_m = room;
            uint32_t drafts[8] = {0};
            uint32_t m = propose_drafts(token, max_m, drafts);
            if (m == 0) {
                submit_step(&token, 1, 1);
                if (draft_is_loaded())
                    draft_feed_one(token);
                hist_append(&token, 1);
                token = read_token();
                verify_passes++;
                emitted++;
                int more = emitted < limit && !is_stop(token) && position < cap;
                int act = report_token(token, turn, 1);
                if (!act || !more) {
                    check(!act, "coordinator and agent stop rules differ");
                    break;
                }
                continue;
            }
            uint32_t batch[8] = {0};
            batch[0] = token;
            memcpy(batch + 1, drafts, m * sizeof(uint32_t));
            verify_tokens_step(batch, 1 + m);
            verify_passes++;
            uint32_t out[8] = {0};
            read_verify_tokens(out, 1 + m);
            uint32_t kept = 0;
            while (kept < m && drafts[kept] == out[kept] && !is_stop(out[kept]))
                kept++;
            uint32_t eff_kept = 0;
            int done = 0;
            for (uint32_t k = 0; k <= kept; ++k) {
                uint32_t tok = out[k];
                emitted++;
                eff_kept = k;
                int more = emitted < limit && !is_stop(tok) && (position + 1 + k) < cap;
                int act = report_token(tok, turn, 1);
                if (!act || !more) {
                    check(!act, "coordinator and agent stop rules differ");
                    done = 1;
                    break;
                }
            }
            commit_verify_state(eff_kept, m);
            draft_commit_state(eff_kept);
            hist_append(batch, 1 + eff_kept);
            token = out[eff_kept];
            if (done)
                break;
        }
        printf("Local feedback (speculative): generated=%u passes=%u stop=%s\n",
               emitted, verify_passes,
               is_stop(token) ? "eos" : emitted == limit ? "limit" : "revoked");
        fflush(stdout);
        return;
    }
    for (uint32_t emitted = 1; !stopping; emitted++) {
        int next = emitted < limit && !is_stop(token) && position < number(image, "capacity");
        int active = report_and_decode(token, turn, next);
        if (next && overlap_reports)
            copies++;
        if (!active || !next) {
            check(!active, "coordinator and agent stop rules differ");
            printf("Local feedback: generated=%u %s=%u stop=%s\n", emitted, feedback_counter, copies,
                   is_stop(token)     ? "eos"
                   : emitted == limit ? "limit"
                                      : "revoked");
            fflush(stdout);
            break;
        }
        if (!overlap_reports) {
            submit_step(NULL, 1, 1);
            copies++;
        }
        token = read_token();
    }
}
static void serve(void) {
    char *path = route("recv");
    J *turn = json_object_new_object();
    uint32_t turn_emitted = 0, turn_limit = default_generate_limit;
    int turn_ended = 0;
    uint32_t pending_batch[8] = {0}, pending_m = 0, pending_got = 0;
    while (!stopping) {
        heartbeat();
        Reply r = {0};
        int from_peer = 0;
        if (webrtc_ctx.enabled) {
            if (!inbox_pop(&r, &from_peer, 250))
                continue;
        } else {
            size_t row_cap = (hidden_row_bytes > sizeof(uint32_t) ? hidden_row_bytes : sizeof(uint32_t)) + 3 * sizeof(uint32_t);
            size_t limit = first_layer ? chunk_limit() * hidden_row_bytes
                                       : (size_t)number(image, "capacity") * row_cap;
            r = request(path, NULL, 0, limit);
            if (r.status == 204) {
                release(&r);
                continue;
            }
        }
        check(r.meta != NULL && strcmp(r.kind, "bundle") != 0, "invalid mailbox response");
        if (field(r.meta, "conv"))
            check(number(r.meta, "conv") == 0, "single slot required");
        if (!strcmp(r.kind, "stop")) {
            release(&r);
            break;
        }
        if (webrtc_ctx.enabled && !from_peer && field(r.meta, "pseq")) {
            uint64_t pseq = (uint64_t)json_object_get_int64(field(r.meta, "pseq"));
            pthread_mutex_lock(&webrtc_ctx.mu);
            int dup = (pseq > 0 && pseq <= webrtc_ctx.last_rx_pseq);
            if (pseq > webrtc_ctx.last_rx_pseq)
                webrtc_ctx.last_rx_pseq = pseq;
            pthread_mutex_unlock(&webrtc_ctx.mu);
            if (dup) {
                release(&r);
                continue;
            }
        }
        if (!strcmp(r.kind, "unlink")) {
            if (field(r.meta, "stage"))
                webrtc_unlink(number(r.meta, "stage"));
            release(&r);
            continue;
        }
        if (!strcmp(r.kind, "relink")) {
            if (field(r.meta, "stage"))
                webrtc_relink(number(r.meta, "stage"));
            release(&r);
            continue;
        }
        if (!strcmp(r.kind, "go") || !strcmp(r.kind, "reset")) {
            if (field(r.meta, "epoch"))
                epoch = number(r.meta, "epoch");
            pthread_mutex_lock(&webrtc_ctx.mu);
            webrtc_ctx.last_rx_pseq = 0;
            pthread_mutex_unlock(&webrtc_ctx.mu);
            turn_emitted = 0;
            turn_ended = 0;
            pending_m = pending_got = 0;
            hist_clear();
            reset_state();
            draft_reset_state();
            if (!strcmp(r.kind, "go"))
                webrtc_on_go();
        } else if (!strcmp(r.kind, "prompt")) {
            check(!first_layer && r.n > 0 && r.n % 4 == 0, "invalid prompt bytes");
            if (pending_m > 0) {
                commit_verify_state(pending_got, pending_m);
                draft_commit_state(pending_got);
                hist_append(pending_batch, 1 + pending_got);
                pending_m = pending_got = 0;
            }
            json_object_put(turn);
            turn = json_object_get(r.meta);
            turn_emitted = 0;
            turn_ended = 0;
            turn_limit = field(r.meta, "limit") ? number(r.meta, "limit") : default_generate_limit;
            {
                J *sp = field(r.meta, "sampling");
                float temp = (sp && field(sp, "temperature")) ? (float)json_object_get_double(field(sp, "temperature")) : 0.0f;
                float top_p = (sp && field(sp, "top_p")) ? (float)json_object_get_double(field(sp, "top_p")) : 1.0f;
                uint32_t top_k = (sp && field(sp, "top_k")) ? number(sp, "top_k") : 0;
                uint64_t seed = (sp && field(sp, "seed")) ? number64(sp, "seed") : 0;
                qwen4_sampler_configure(&sampler_cfg, temp, top_p, top_k, seed);
            }
            uint32_t *ids = (uint32_t *)r.data, token = 0,
                     max = (uint32_t)chunk_limit();
#ifdef YGARATY_PACKED_METAL
            if (last_layer == model_layers && field(image, "prefillSingle") && max < prefill_max_tile())
                max = prefill_max_tile();
#endif
            size_t n = r.n / 4;
            hist_append(ids, n);
            draft_prefill(ids, (uint32_t)n);
            for (size_t i = 0; i < n; i += max) {
                uint32_t k = n - i < max ? (uint32_t)(n - i) : max;
                if (stopping) break;
                submit_step(ids + i, k, i + k == n);
                prefill_heartbeat(turn, i + k);
                if (last_layer < model_layers)
                    forward_hidden_ex(k, i + k == n, turn, i + k < n);
                else if (i + k == n)
                    token = read_token();
            }
            flush_forward_hidden();
            if (stopping || last_layer < model_layers) {
                release(&r);
                continue;
            }
            if (local_feedback && field(turn, "generation") && field(turn, "limit"))
                local_turn(token, turn);
            else
                report_token(token, turn, 0);
        } else if (!strcmp(r.kind, "prompt_hidden")) {
#if defined(YGARATY_PACKED_METAL) || defined(YGARATY_VULKAN)
            check(!first_layer && r.n > 0 && hidden_row_bytes > 0, "invalid prompt_hidden bytes");
            int has_mrope = field(r.meta, "mrope") && json_object_get_boolean(field(r.meta, "mrope"));
            size_t n = 0;
            const uint32_t *mrope_all = NULL;
            const unsigned char *hdata = (const unsigned char *)r.data;
            if (has_mrope) {
                n = number(r.meta, "tokens");
                check(n > 0 && r.n == n * hidden_row_bytes + 3 * n * sizeof(uint32_t),
                      "invalid prompt_hidden+mrope bytes");
                mrope_all = (const uint32_t *)(hdata + n * hidden_row_bytes);
            } else {
                check(r.n % hidden_row_bytes == 0, "invalid prompt_hidden bytes");
                n = r.n / hidden_row_bytes;
            }
            if (pending_m > 0) {
                commit_verify_state(pending_got, pending_m);
                draft_commit_state(pending_got);
                hist_append(pending_batch, 1 + pending_got);
                pending_m = pending_got = 0;
            }
            json_object_put(turn);
            turn = json_object_get(r.meta);
            turn_emitted = 0;
            turn_ended = 0;
            turn_limit = field(r.meta, "limit") ? number(r.meta, "limit") : default_generate_limit;
            {
                J *sp = field(r.meta, "sampling");
                float temp = (sp && field(sp, "temperature")) ? (float)json_object_get_double(field(sp, "temperature")) : 0.0f;
                float top_p = (sp && field(sp, "top_p")) ? (float)json_object_get_double(field(sp, "top_p")) : 1.0f;
                uint32_t top_k = (sp && field(sp, "top_k")) ? number(sp, "top_k") : 0;
                uint64_t seed = (sp && field(sp, "seed")) ? number64(sp, "seed") : 0;
                qwen4_sampler_configure(&sampler_cfg, temp, top_p, top_k, seed);
            }
            uint32_t token = 0, max = (uint32_t)chunk_limit();
            if (last_layer == model_layers && field(image, "prefillHiddenSingle") && max < prefill_max_tile())
                max = prefill_max_tile();
            for (size_t i = 0; i < n; i += max) {
                uint32_t k = n - i < max ? (uint32_t)(n - i) : max;
                if (stopping) break;
                submit_hidden_step(hdata + i * hidden_row_bytes, k, i + k == n, mrope_all, n, i);
                prefill_heartbeat(turn, i + k);
                if (last_layer < model_layers)
                    forward_hidden_ex(k, i + k == n, turn, i + k < n);
                else if (i + k == n)
                    token = read_token();
            }
            flush_forward_hidden();
            if (stopping || last_layer < model_layers) {
                release(&r);
                continue;
            }
            if (local_feedback && field(turn, "generation") && field(turn, "limit"))
                local_turn(token, turn);
            else
                report_token(token, turn, 0);
#else
            die("prompt_hidden requires native Metal or Vulkan Tape stage");
#endif
        } else if (!strcmp(r.kind, "vision_patches")) {
#if defined(YGARATY_PACKED_METAL) || defined(YGARATY_VULKAN)
            uint32_t n_patches = number(r.meta, "n_patches");
            uint32_t grid_h = number(r.meta, "grid_h");
            uint32_t grid_w = number(r.meta, "grid_w");
            uint32_t out_bytes = 0;
            void *emb = run_vision_step(r.data, (uint32_t)r.n, n_patches, grid_h, grid_w, &out_bytes);
            J *reply_meta = json_object_new_object();
            json_object_object_add(reply_meta, "tokens", json_object_new_int64(vision_n_merged));
            if (field(r.meta, "turn"))
                json_object_object_add(reply_meta, "turn", json_object_get(field(r.meta, "turn")));
            Reply sr = send_output("vision_hidden", reply_meta, emb, out_bytes);
            release(&sr);
            json_object_put(reply_meta);
            free(emb);
#else
            die("vision_patches requires native Metal or Vulkan Tape stage");
#endif
        } else if (!strcmp(r.kind, "token")) {
            check(!first_layer, "unexpected token input");
            uint32_t id = number(r.meta, "token");
            if (webrtc_ctx.enabled) {
                if (turn_ended) {
                    release(&r);
                    continue;
                }
                if (from_peer)
                    report_fed_token(id, turn);
                turn_emitted++;
                if (is_stop(id) || (turn_limit > 0 && turn_emitted >= turn_limit)) {
                    if (pending_m > 0) {
                        uint32_t k = (pending_got < pending_m && id == pending_batch[1 + pending_got])
                                         ? (pending_got + 1)
                                         : pending_got;
                        commit_verify_state(k, pending_m);
                        draft_commit_state(k);
                        hist_append(pending_batch, 1 + k);
                        pending_m = pending_got = 0;
                    }
                    turn_ended = 1;
                    release(&r);
                    continue;
                }
            } else {
                turn_emitted++;
            }
            if (pending_m > 0) {
                if (pending_got < pending_m && id == pending_batch[1 + pending_got]) {
                    pending_got++;
                    release(&r);
                    continue;
                }
                commit_verify_state(pending_got, pending_m);
                draft_commit_state(pending_got);
                hist_append(pending_batch, 1 + pending_got);
                pending_m = pending_got = 0;
            }
            uint32_t cap = number(image, "capacity");
            int can_spec = has_verify_program() &&
                           (sampler_cfg.temperature <= 0.0f || sampler_cfg.top_k == 1) &&
                           last_layer < model_layers;
            if (can_spec) {
                uint32_t rem_gen = (turn_limit > turn_emitted + 1) ? (turn_limit - turn_emitted - 1) : 0;
                uint32_t rem_ctx = (position + 1 < cap) ? (cap - position - 1) : 0;
                uint32_t room = rem_gen < rem_ctx ? rem_gen : rem_ctx;
                uint32_t max_m = verify_max_drafts();
                if (max_m > room)
                    max_m = room;
                uint32_t drafts[8] = {0};
                uint32_t m = propose_drafts(id, max_m, drafts);
                if (m > 0) {
                    pending_batch[0] = id;
                    memcpy(pending_batch + 1, drafts, m * sizeof(uint32_t));
                    pending_m = m;
                    pending_got = 0;
                    verify_tokens_step(pending_batch, 1 + m);
                    forward_hidden_spec(1 + m, drafts, m, turn);
                    release(&r);
                    continue;
                }
            }
            submit_step(&id, 1, 1);
            if (draft_is_loaded())
                draft_feed_one(id);
            hist_append(&id, 1);
            if (last_layer < model_layers)
                forward_hidden(1, 1, turn);
            else
                report_token(read_token(), turn, 0);
        } else if (!strcmp(r.kind, "hidden")) {
            uint32_t n = number(r.meta, "tokens"), capacity = number(image, "capacity");
            J *jdrafts = field(r.meta, "drafts");
            uint32_t max_in = (jdrafts && has_verify_program()) ? (1 + verify_max_drafts()) : chunk_limit();
            if (chunk_limit() > max_in)
                max_in = chunk_limit();
            check(first_layer && n && n <= max_in && position <= capacity &&
                  n <= capacity-position && r.n == (size_t)n * hidden_row_bytes, "invalid hidden input");
            {
                J *sp = field(r.meta, "sampling");
                if (sp) {
                    float temp = field(sp, "temperature") ? (float)json_object_get_double(field(sp, "temperature")) : 0.0f;
                    float top_p = field(sp, "top_p") ? (float)json_object_get_double(field(sp, "top_p")) : 1.0f;
                    uint32_t top_k = field(sp, "top_k") ? number(sp, "top_k") : 0;
                    uint64_t seed = field(sp, "seed") ? number64(sp, "seed") : 0;
                    qwen4_sampler_configure(&sampler_cfg, temp, top_p, top_k, seed);
                }
            }
            int emit = json_object_get_boolean(need(r.meta, "emit"));
            if (jdrafts && count(jdrafts) > 0) {
                uint32_t m = (uint32_t)count(jdrafts);
                check(has_verify_program() && emit && n == 1 + m && m <= verify_max_drafts(),
                      "invalid speculative hidden batch");
                verify_hidden_step(r.data, (uint32_t)r.n, n);
                check(last_layer == model_layers, "multi-hop speculative middle stage not configured");
                uint32_t out[8] = {0}, accepted[8] = {0};
                read_verify_tokens(out, n);
                accepted[0] = out[0];
                uint32_t kept = 0;
                for (uint32_t i = 0; i < m; ++i) {
                    uint32_t d = num(item(jdrafts, i));
                    if (d == out[i] && !is_stop(out[i])) {
                        accepted[++kept] = out[i + 1];
                    } else {
                        break;
                    }
                }
                for (uint32_t k = 0; k <= kept; ++k) {
                    if (is_stop(accepted[k])) {
                        kept = k;
                        break;
                    }
                }
                commit_verify_state(kept, m);
                report_tokens_batch(accepted, 1 + kept, r.meta);
            } else {
                hidden_step(r.data, (uint32_t)r.n, n, emit);
                position += n;
                if (last_layer < model_layers)
                    forward_hidden(n, emit, r.meta);
                else if (emit)
                    report_token(read_token(), r.meta, 0);
            }
        } else
            die("unsupported mailbox message");
        release(&r);
    }
    free(path);
    flush_forward_hidden();
    json_object_put(turn);
}
static void add_header(const char *name, const char *value) {
    check(*value && strspn(value, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-=") ==
                        strlen(value),
          "invalid credential");
    char *p = NULL;
    check(asprintf(&p, "%s: %s", name, value) > 0, "header");
    headers = curl_slist_append(headers, p);
    free(p);
    if (!headers)
        die("header allocation");
}
// Relinquish an admitted slot on a local failure, including failed weight verification.
static size_t discard(char *p, size_t size, size_t n, void *arg) {
    (void)p;
    (void)arg;
    return size * n;
}
static void leave_on_exit(void) {
    if (!worker[0])
        return;
    CURL *leave = curl_easy_init();
    if (!leave)
        return;
    char path[2304];
    snprintf(path, sizeof(path), "%s/api/leave/%s", origin, worker);
    curl_easy_setopt(leave, CURLOPT_URL, path);
    curl_easy_setopt(leave, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(leave, CURLOPT_WRITEFUNCTION, discard);
    curl_easy_setopt(leave, CURLOPT_TIMEOUT, 3L);
    const char *cert = getenv("YGARATY_LAN_CERT");
    if (cert)
        curl_easy_setopt(leave, CURLOPT_CAINFO, cert);
    curl_easy_setopt(leave, CURLOPT_POSTFIELDS, "{}");
    (void)curl_easy_perform(leave);
    curl_easy_cleanup(leave);
}
static void connect_to(const char *link) {
    const char *frag = strchr(link, '#');
    const char *key = frag ? strstr(frag, "key=") : NULL;
    check(key && (key == frag + 1 || key[-1] == '&') && frag - link < (ptrdiff_t)sizeof(origin),
          "expected session link with #key");
    check(!strncmp(link, "http://", 7) || !strncmp(link, "https://", 8), "HTTP(S) required");
    memcpy(origin, link, (size_t)(frag - link));
    size_t n = strlen(origin);
    while (n && origin[n - 1] == '/')
        origin[--n] = 0;
    check(!strchr(origin, '@') && !strchr(origin, '?') && !strchr(origin, '#'), "invalid session URL");
    const char *val = key + 4;
    size_t klen = strcspn(val, "&");
    char kbuf[256];
    check(klen > 0 && klen < sizeof(kbuf), "invalid key length");
    memcpy(kbuf, val, klen);
    kbuf[klen] = 0;
    add_header("X-Key", kbuf);
    http = curl_easy_init();
    forward_http = curl_easy_init();
    if (!http || !forward_http)
        die("curl initialization");
    CURL *handles[2] = {http, forward_http};
    const char *cert = getenv("YGARATY_LAN_CERT");
    for (int i = 0; i < 2; ++i) {
        curl_easy_setopt(handles[i], CURLOPT_WRITEFUNCTION, body);
        curl_easy_setopt(handles[i], CURLOPT_HEADERFUNCTION, header);
        curl_easy_setopt(handles[i], CURLOPT_TIMEOUT, 60L);
        curl_easy_setopt(handles[i], CURLOPT_CONNECTTIMEOUT, 10L);
        curl_easy_setopt(handles[i], CURLOPT_TCP_KEEPALIVE, 1L);
        if (cert)
            curl_easy_setopt(handles[i], CURLOPT_CAINFO, cert);
    }
}
static uint32_t activation_width(J *stage_image, J *config) {
    // Inkling sends residual block streams alongside the current stream.
    // The compiler records their combined width in the stage image.
    if (field(stage_image, "range") && field(stage_image, "hidden"))
        return number(stage_image, "hidden");
    return number(config, "hidden");
}

static void verify_assignment(J *a) {
    check(json_object_equal(need(a, "manifest"), need(image, "manifest")),
          "assignment manifest differs from compiled image");
    J *f = need(a, "fixture"), *range = field(image, "range");
    J *config = need(need(image, "manifest"), "config");
    model_layers = number(config, "layers");
    uint32_t hidden = activation_width(image, config);
    size_t chunks = chunk_limit();
    check(model_layers && hidden && chunks && chunks <= UINT32_MAX / sizeof(float) / hidden,
          "invalid stage dimensions");
    hidden_row_bytes = hidden * sizeof(float);
    last_layer = model_layers;
    if (range) {
        check(json_object_equal(range, need(need(a, "assignment"), "layers")) && !strcmp(str(need(f, "wire")), "f32"),
              "pipeline range or wire mismatch");
        check(count(range) == 2, "invalid layer range");
        first_layer = num(item(range, 0));
        last_layer = num(item(range, 1));
        check(first_layer < last_layer && last_layer <= model_layers, "invalid layer bounds");
    }
    const char *delivery = str(need(a, "delivery"));
    int ok_delivery = !strcmp(delivery, "local") ||
                      (!strcmp(delivery, "spaces") && number(image, "format") == 2);
    spaces_delivery = !strcmp(delivery, "spaces");
    const char *rt = str(need(f, "route"));
    int ok_route = !strcmp(rt, "relay") ||
                   (!strcmp(rt, "webrtc") && (webrtc_available() || number(f, "stages") <= 1));
    check(ok_delivery && ok_route &&
              number(f, "stages") == (range ? number(image, "stages") : 1) && number(f, "conversations") == 1 &&
              number(f, "max_positions") == number(image, "capacity") &&
              number(f, "max_tokens") <= chunk_limit() &&
              (!strcmp(str(need(f, "kv")), "f16") ||
               (!strcmp(str(need(f, "kv")), "f32") && number(image, "format") == 2)) &&
              !json_object_get_boolean(field(f, "batch")) &&
              !json_object_get_boolean(field(f, "digests")),
          "unsupported assignment");
    J *files = need(image, "files"), *hashes = need(a, "hashes"), *sizes = need(a, "file_bytes");
    json_object_object_foreach(files, name, spec) {
        check(!strcmp(str(need(hashes, name)), str(need(spec, "sha256"))) &&
                  number(sizes, name) == number(spec, "length"),
              "assignment tensor mismatch");
    }
    int64_t max = json_object_get_int64(need(f, "memory_budget_bytes"));
    check(max > 0, "invalid memory budget");
    const char *mode = getenv("YGARATY_C_FEEDBACK");
    if (mode && !strcmp(mode, "local"))
        check(!range && json_object_get_boolean(field(f, "local_feedback_ack")) &&
              json_object_get_boolean(field(f, "local_loop")), "coordinator does not support local feedback");
}
static void configure_feedback(J *f) {
    J *range = field(image, "range");
    const char *mode = getenv("YGARATY_C_FEEDBACK");
    check(!mode || !strcmp(mode, "local") || !strcmp(mode, "relay"),
          "YGARATY_C_FEEDBACK expects local or relay");
    default_generate_limit = field(f, "generate") ? number(f, "generate") : number(image, "capacity");
    if (field(f, "stop_ids") && !stop_ids)
        stop_ids = json_object_get(field(f, "stop_ids"));
    if (field(f, "draft") && field(field(f, "draft"), "n"))
        ngram_max_n = number(field(f, "draft"), "n");
    local_feedback = !range && json_object_get_boolean(field(f, "local_feedback_ack")) &&
                     json_object_get_boolean(field(f, "local_loop")) && (!mode || strcmp(mode, "relay"));
    if (local_feedback) {
        const char *report = getenv("YGARATY_C_REPORT");
        check(!report || !strcmp(report,"async") || !strcmp(report,"sync"), "YGARATY_C_REPORT expects async or sync");
        overlap_reports = !report || !strcmp(report,"async");
        printf("Token reporting: %s\n", overlap_reports ? "async" : "sync");
        const char *copy_mode = getenv("YGARATY_C_FEEDBACK_COPY");
        check(!copy_mode || !strcmp(copy_mode, "batched") || !strcmp(copy_mode, "separate"),
              "YGARATY_C_FEEDBACK_COPY expects batched or separate");
        batch_feedback_copy = !copy_mode || !strcmp(copy_mode, "batched");
    }
}
static void open_image(const char *file) {
    image = json_object_from_file(file);
    check(image != NULL, "invalid local agent image");
    uint32_t version = number(image, "format");
#if defined(YGARATY_PACKED_METAL)
    check(version == 1 || (version == 2 && !strcmp(str(need(image,"target")), "metal-ir-v2")),
          "unsupported local Metal image format");
#elif defined(YGARATY_VULKAN)
    check(version == 1 || (version == 2 && !strcmp(str(need(image,"target")), "vulkan-ir-v2")),
          "unsupported local Vulkan image format");
#else
    check(version == 1, "unsupported local agent image format");
#endif
    prepare_backend();
}

#if defined(YGARATY_PACKED_METAL) || defined(YGARATY_VULKAN)
static double replay_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
// Exercise the same upload, dispatch, sampler and readback as a connected
// contributor. The request names input token IDs to avoid tokenizer differences.
static void replay_image(const char *file, const char *request) {
    open_image(file);
    check(number(image,"format") == 2, "replay requires a format 2 image");
    J *req = json_object_from_file(request);
    check(req != NULL, "invalid replay request");
    J *prompt = need(req, "prompt");
    uint32_t steps = number(req, "generate"), vocab = number(image, "vocab");
    check(count(prompt) && steps && count(prompt)+steps-1 <= number(image,"capacity"),
          "replay exceeds context");
    load_stage();
    if (draft_image_file && has_verify_program())
        draft_open_and_load(draft_image_file, verify_max_drafts());
    uint32_t trials = field(req, "trials") ? number(req, "trials") : 1;
    if (!trials)
        trials = 1;
    for (uint32_t tr = 0; tr < trials; ++tr) {
        reset_state();
        draft_reset_state();
        hist_clear();
        double begin = replay_now_s();
        for (size_t i=0; i<count(prompt);) {
            check(!stopping, "replay cancelled");
            uint32_t ids[512];
            size_t limit = field(image, "prefillSingle") ? prefill_max_tile() : chunk_limit();
            size_t n = count(prompt) - i;
            if (n > limit) n = limit;
            if (n > 512) n = 512;
            for (size_t k=0; k<n; ++k) ids[k] = num(item(prompt, i+k));
            hist_append(ids, n);
            draft_prefill(ids, (uint32_t)n);
            submit_step(ids, (uint32_t)n, i+n == count(prompt));
            i += n;
        }
        uint32_t token = read_token();
        double prefill = replay_now_s() - begin;
        if (tr == 0 && field(req, "logits")) {
            float *values = readback(number(image,"logits"),vocab*sizeof(float));
            FILE *out = fopen(str(need(req,"logits")),"wb");
            check(out && fwrite(values,sizeof(float),vocab,out)==vocab && fclose(out)==0,"write logits");
            free(values);
        }
        J *tokens = json_object_new_array();
        json_object_array_add(tokens,json_object_new_int64(token));
        uint32_t verify_passes = 0;
        double start = replay_now_s();
        if (has_verify_program()) {
            uint32_t cap = number(image, "capacity");
            uint32_t generated = 1;
            while (generated < steps) {
                uint32_t rem_gen = steps - generated - 1;
                uint32_t rem_ctx = (position + 1 < cap) ? (cap - position - 1) : 0;
                uint32_t room = rem_gen < rem_ctx ? rem_gen : rem_ctx;
                uint32_t max_m = verify_max_drafts();
                if (max_m > room)
                    max_m = room;
                uint32_t drafts[8] = {0};
                uint32_t m = propose_drafts(token, max_m, drafts);
                if (m == 0) {
                    submit_step(&token, 1, 1);
                    if (draft_is_loaded())
                        draft_feed_one(token);
                    hist_append(&token, 1);
                    token = read_token();
                    json_object_array_add(tokens, json_object_new_int64(token));
                    generated++;
                    verify_passes++;
                    continue;
                }
                uint32_t batch[8] = {0}, out[8] = {0};
                batch[0] = token;
                memcpy(batch + 1, drafts, m * sizeof(uint32_t));
                verify_tokens_step(batch, 1 + m);
                verify_passes++;
                read_verify_tokens(out, 1 + m);
                uint32_t kept = 0;
                while (kept < m && drafts[kept] == out[kept])
                    kept++;
                uint32_t eff_kept = 0;
                for (uint32_t k = 0; k <= kept && generated < steps; ++k) {
                    json_object_array_add(tokens, json_object_new_int64(out[k]));
                    generated++;
                    eff_kept = k;
                }
                commit_verify_state(eff_kept, m);
                draft_commit_state(eff_kept);
                hist_append(batch, 1 + eff_kept);
                token = out[eff_kept];
            }
        } else {
            for (uint32_t i=1; i<steps; ++i) {
                submit_step(&token,1,1);
                token = read_token();
                json_object_array_add(tokens,json_object_new_int64(token));
                verify_passes++;
            }
        }
        printf("{\"trial\":%u,\"tokens\":%s,\"prefill_seconds\":%.9f,\"decode_seconds\":%.9f,\"passes\":%u}\n",
               tr, json(tokens), prefill,
               replay_now_s() - start, verify_passes);
        fflush(stdout);
        json_object_put(tokens);
    }
    json_object_put(req);
    draft_close_stage();
    json_object_put(image);
    close_stage();
}
#endif
static void run_agent(const char *file, const char *link) {
    open_image(file);
    connect_to(link);
    J *join = json_object_new_object(), *adapter = json_object_new_object(),
      *limits = json_object_new_object();
    json_object_object_add(adapter, "description", json_object_new_string(adapter_name));
    json_object_object_add(join, "adapter", adapter);
    json_object_object_add(join, "backend", json_object_new_string(backend_name));
    json_object_object_add(join, "runtime", json_object_new_string("native-c"));
    uint64_t caps[6];
    device_limits(caps);
    const char *keys[] = {"maxBufferSize", "maxStorageBufferBindingSize",
                          "maxStorageBuffersPerShaderStage", "maxComputeWorkgroupStorageSize",
                          "maxComputeInvocationsPerWorkgroup"};
    for (unsigned i = 0; i < 5; i++)
        json_object_object_add(limits, keys[i], json_object_new_int64((int64_t)caps[i]));
    json_object_object_add(join, "limits", limits);
    J *caps_image = json_object_new_object();
    J *range = field(image, "range");
    if (range) {
        range = json_object_get(range);
    } else {
        range = json_object_new_array();
        json_object_array_add(range, json_object_new_int(0));
        json_object_array_add(range, json_object_get(need(need(need(image, "manifest"), "config"), "layers")));
    }
    json_object_object_add(caps_image, "version", json_object_new_int(1));
    json_object_object_add(caps_image, "profile", json_object_new_string("image"));
#ifdef YGARATY_PACKED_METAL
    json_object_object_add(caps_image, "metal_tape", json_object_new_boolean(number(image, "format") == 2));
#endif
#if defined(YGARATY_PACKED_METAL) || defined(YGARATY_VULKAN)
    json_object_object_add(caps_image, "native_tape", json_object_new_boolean(number(image, "format") == 2));
    json_object_object_add(caps_image, "draft", json_object_new_boolean(number(image, "format") == 2));
#endif
    json_object_object_add(caps_image, "webrtc", json_object_new_boolean(webrtc_available()));
    json_object_object_add(caps_image, "layers", range);
    json_object_object_add(caps_image, "stages", json_object_new_int(field(image, "stages") ? number(image,"stages") : 1));
    json_object_object_add(caps_image, "capacity", json_object_get(need(image, "capacity")));
    json_object_object_add(caps_image, "chunk", json_object_new_int64(chunk_limit()));
    json_object_object_add(join, "capabilities", caps_image);
    J *joined = api("/api/join", json(join));
    if (field(joined, "offer")) {
        check(json_object_equal(need(joined, "cases"), need(image, "cases")), "admission kernels differ");
        verify_assignment(need(joined, "offer"));
        json_object_object_add(join, "confirm", json_object_get(need(joined, "confirm")));
        json_object_put(joined);
        joined = api("/api/join", json(join));
    }
    json_object_put(join);
    if (field(joined, "accepted") && !json_object_get_boolean(field(joined, "accepted"))) {
        if (getenv("YGARATY_AUTO_RESOLVE")) {
            fprintf(stderr, "Reservation declined: %s\n", str(need(joined, "reason")));
            exit(75);
        }
        die(field(joined, "reason") ? str(field(joined, "reason")) : "reservation declined");
    }
    const char *id = str(need(joined, "id"));
    check(strlen(id) < sizeof(worker) && strspn(id, "0123456789abcdef") == strlen(id),
          "invalid worker identifier");
    strcpy(worker, id);
    if (field(joined, "worker_key"))
        add_header("X-Worker-Key", str(field(joined, "worker_key")));
    check(json_object_equal(need(need(joined, "selftest"), "cases"), need(image, "cases")),
          "admission kernels differ");
    if (field(joined, "memory_budget_bytes")) {
        int64_t b = json_object_get_int64(field(joined, "memory_budget_bytes"));
        check(b > 0, "invalid contribution budget");
        budget = b;
    }
    atexit(leave_on_exit);
    json_object_put(joined);
    selftest();
    J *admitted = post("selftest", "{}");
    if (!json_object_get_boolean(need(admitted, "ok"))) {
        fprintf(stderr, "GPU admission failed: %.200s\n", str(need(admitted, "reason")));
        exit(1);
    }
    J *assignment = json_object_get(need(admitted, "assignment"));
    verify_assignment(assignment);
    configure_feedback(need(assignment, "fixture"));
    budget = (uint64_t)json_object_get_int64(need(need(assignment, "fixture"), "memory_budget_bytes"));
    json_object_put(admitted);
    double start = (double)time(NULL);
    load_stage();
    if (!first_layer && draft_image_file && has_verify_program())
        draft_open_and_load(draft_image_file, verify_max_drafts());
    webrtc_start(assignment);
    json_object_put(assignment);
    char status[256];
    snprintf(
        status, sizeof(status),
        "{\"loadMs\":%.0f,\"allocated\":%llu,\"peak\":%llu,\"downloadedBytes\":%llu,\"cachedBytes\":%llu}",
        (time(NULL) - start) * 1000, (unsigned long long)allocated, (unsigned long long)allocated,
        (unsigned long long)downloaded, (unsigned long long)cached_bytes);
    json_object_put(post("ready", status));
    printf("Inference backend: standalone C %s on %s, layers [%u,%u), route=%s, feedback=%s%s\n",
           backend_name, adapter_name, first_layer, last_layer,
           webrtc_ctx.enabled ? "webrtc" : "relay",
           local_feedback ? "local" : "relay",
           local_feedback ? feedback_detail() : "");
    fflush(stdout);
    serve();
    webrtc_stop();
    json_object_put(post("leave", "{}"));
    worker[0] = 0;
    curl_slist_free_all(headers);
    curl_easy_cleanup(forward_http);
    curl_easy_cleanup(http);
    json_object_put(stop_ids);
    draft_close_stage();
    free(tok_history);
    json_object_put(image);
    close_stage();
}
int main(int argc, char **argv) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
    gguf_dir = getenv("YGARATY_GGUF_DIR");
    draft_image_file = getenv("YGARATY_DRAFT_IMAGE");
    while (argc >= 4 && (!strcmp(argv[1], "--gguf-dir") || !strcmp(argv[1], "--draft-image"))) {
        if (!strcmp(argv[1], "--gguf-dir"))
            gguf_dir = argv[2];
        else
            draft_image_file = argv[2];
        argv += 2;
        argc -= 2;
    }
    if (argc != 2 && argc != 4) {
        fprintf(stderr, "Usage: ygaraty-agent [--gguf-dir DIR] [--draft-image FILE] --check | --image FILE SESSION_LINK (Metal also accepts --replay FILE REQUEST.json)\n");
        return 2;
    }
    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    open_device();
    if (argc == 2 && !strcmp(argv[1], "--check")) {
        probe();
    } else if (argc == 4 && !strcmp(argv[1], "--image"))
        run_agent(argv[2], argv[3]);
#if defined(YGARATY_PACKED_METAL) || defined(YGARATY_VULKAN)
    else if (argc == 4 && !strcmp(argv[1], "--replay"))
        replay_image(argv[2], argv[3]);
#endif
    else
        die("invalid arguments");
    close_device();
    return 0;
}
