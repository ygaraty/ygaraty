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
static CURL *http;
static struct curl_slist *headers;
static uint64_t allocated, downloaded, budget;
static uint32_t position, sequence, epoch;
static time_t beat;
static int local_feedback, batch_feedback_copy;
static J *stop_ids;
static uint32_t first_layer, last_layer, model_layers, hidden_row_bytes;
static const char *gguf_dir;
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
        while (end < len && isalpha((unsigned char)ptr[end]))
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
static Reply request(const char *path, const void *post, size_t bytes, size_t limit) {
    Reply r = {.limit = limit};
    char *url = NULL;
    check(asprintf(&url, "%s%s", origin, path) > 0, "URL allocation");
    curl_easy_setopt(http, CURLOPT_URL, url);
    curl_easy_setopt(http, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(http, CURLOPT_WRITEDATA, &r);
    curl_easy_setopt(http, CURLOPT_HEADERDATA, &r);
    if (post) {
        curl_easy_setopt(http, CURLOPT_POSTFIELDS, post);
        curl_easy_setopt(http, CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)bytes);
    } else
        curl_easy_setopt(http, CURLOPT_HTTPGET, 1L);
    CURLcode rc;
    // Only numbered outputs can be replayed. The caller built the URL (including n)
    // and owns the immutable payload until this request returns.
    int numbered = !strncmp(path, "/api/send/", 10);
    for (unsigned attempt = 0; ; attempt++) {
        rc = curl_easy_perform(http);
        curl_easy_getinfo(http, CURLINFO_RESPONSE_CODE, &r.status);
        int uncertain = rc == CURLE_GOT_NOTHING || rc == CURLE_RECV_ERROR ||
                        rc == CURLE_SEND_ERROR || rc == CURLE_PARTIAL_FILE ||
                        rc == CURLE_OPERATION_TIMEDOUT || rc == CURLE_COULDNT_CONNECT;
        if (!numbered || stopping || attempt >= 5 ||
            (!uncertain && !(rc == CURLE_OK && r.status == 429 && r.retry_after)))
            break;
        curl_off_t after = 0;
        curl_easy_getinfo(http, CURLINFO_RETRY_AFTER, &after);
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
    if (time(NULL) - beat >= 8) {
        json_object_put(post("heartbeat", "{}"));
        beat = time(NULL);
    }
}
static Reply fetch(const char *name, size_t limit) {
    char *escaped = curl_easy_escape(http, name, 0), *path = NULL;
    check(escaped && asprintf(&path, "/f/%s", escaped) > 0, "file URL");
    Reply r = request(path, NULL, 0, limit);
    free(path);
    curl_free(escaped);
    return r;
}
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
#elif defined(YGARATY_PACKED_METAL)
#include "metal_packed.inc"
#elif defined(YGARATY_VULKAN)
#include "vulkan_stage.inc"
#else
#include "wgpu_stage.inc"
#endif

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
static Reply send_output(const char *kind, J *meta, const void *data, size_t bytes) {
    char *escaped = curl_easy_escape(http, json(meta), 0), *path = NULL;
    check(escaped && asprintf(&path, "/api/send/%s?kind=%s&n=%u&meta=%s",
                              worker, kind, sequence++, escaped) > 0, "output path");
    Reply reply = request(path, data, bytes, 1u << 20);
    free(path);
    curl_free(escaped);
    return reply;
}
static int report_token(uint32_t token, J *turn, int direct) {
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
static void forward_hidden(uint32_t n, int emit, J *turn) {
    size_t bytes = (size_t)n * hidden_row_bytes;
    void *data = hidden_output((uint32_t)bytes);
    J *meta = output_metadata(turn);
    json_object_object_add(meta, "tokens", json_object_new_int64(n));
    json_object_object_add(meta, "emit", json_object_new_boolean(emit));
    Reply reply = send_output("hidden", meta, data, bytes);
    release(&reply);
    free(data);
    json_object_put(meta);
}
static int is_stop(uint32_t token) {
    for (size_t i = 0; i < count(stop_ids); i++)
        if (num(item(stop_ids, i)) == token)
            return 1;
    return 0;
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
    uint32_t limit = number(turn, "limit"), copies = 0;
    check(limit > 0, "empty generation budget");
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
    while (!stopping) {
        heartbeat();
        size_t limit = first_layer ? chunk_limit() * hidden_row_bytes
                                   : number(image, "capacity") * sizeof(uint32_t);
        Reply r = request(path, NULL, 0, limit);
        if (r.status == 204) {
            release(&r);
            continue;
        }
        check(r.meta != NULL && strcmp(r.kind, "bundle") != 0, "invalid mailbox response");
        if (field(r.meta, "conv"))
            check(number(r.meta, "conv") == 0, "single slot required");
        if (!strcmp(r.kind, "stop")) {
            release(&r);
            break;
        }
        if (!strcmp(r.kind, "go") || !strcmp(r.kind, "reset")) {
            if (field(r.meta, "epoch"))
                epoch = number(r.meta, "epoch");
            reset_state();
        } else if (!strcmp(r.kind, "prompt")) {
            check(!first_layer && r.n > 0 && r.n % 4 == 0, "invalid prompt bytes");
            json_object_put(turn);
            turn = json_object_get(r.meta);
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
            size_t n = r.n / 4;
            for (size_t i = 0; i < n; i += max) {
                uint32_t k = n - i < max ? (uint32_t)(n - i) : max;
                submit_step(ids + i, k, i + k == n);
                if (last_layer < model_layers)
                    forward_hidden(k, i + k == n, turn);
                else if (i + k == n)
                    token = read_token();
            }
            if (last_layer < model_layers) {
                release(&r);
                continue;
            }
            if (local_feedback && field(turn, "generation") && field(turn, "limit"))
                local_turn(token, turn);
            else
                report_token(token, turn, 0);
        } else if (!strcmp(r.kind, "token")) {
            check(!first_layer, "unexpected token input");
            uint32_t id = number(r.meta, "token");
            submit_step(&id, 1, 1);
            if (last_layer < model_layers)
                forward_hidden(1, 1, turn);
            else
                report_token(read_token(), turn, 0);
        } else if (!strcmp(r.kind, "hidden")) {
            uint32_t n = number(r.meta, "tokens"), capacity = number(image, "capacity");
            check(first_layer && n && n <= chunk_limit() && position <= capacity &&
                  n <= capacity-position && r.n == (size_t)n * hidden_row_bytes, "invalid hidden input");
            hidden_step(r.data, (uint32_t)r.n, n);
            position += n;
            int emit = json_object_get_boolean(need(r.meta, "emit"));
            if (last_layer < model_layers)
                forward_hidden(n, emit, r.meta);
            else if (emit)
                report_token(read_token(), r.meta, 0);
        } else
            die("unsupported mailbox message");
        release(&r);
    }
    free(path);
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
    const char *key = strstr(link, "#key=");
    check(key && key - link < (ptrdiff_t)sizeof(origin), "expected session link with #key");
    check(!strncmp(link, "http://", 7) || !strncmp(link, "https://", 8), "HTTP(S) required");
    memcpy(origin, link, (size_t)(key - link));
    size_t n = strlen(origin);
    while (n && origin[n - 1] == '/')
        origin[--n] = 0;
    check(!strchr(origin, '@') && !strchr(origin, '?') && !strchr(origin, '#'), "invalid session URL");
    add_header("X-Key", key + 5);
    http = curl_easy_init();
    if (!http)
        die("curl initialization");
    curl_easy_setopt(http, CURLOPT_WRITEFUNCTION, body);
    curl_easy_setopt(http, CURLOPT_HEADERFUNCTION, header);
    curl_easy_setopt(http, CURLOPT_TIMEOUT, 60L);
    curl_easy_setopt(http, CURLOPT_CONNECTTIMEOUT, 10L);
    const char *cert = getenv("YGARATY_LAN_CERT");
    if (cert)
        curl_easy_setopt(http, CURLOPT_CAINFO, cert);
}
static void verify_assignment(J *a) {
    check(json_object_equal(need(a, "manifest"), need(image, "manifest")),
          "assignment manifest differs from compiled image");
    J *f = need(a, "fixture"), *range = field(image, "range");
    J *config = need(need(image, "manifest"), "config");
    model_layers = number(config, "layers");
    uint32_t hidden = number(config, "hidden");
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
    check(!strcmp(str(need(a, "delivery")), "local") && !strcmp(str(need(f, "route")), "relay") &&
              number(f, "stages") == (range ? number(image, "stages") : 1) && number(f, "conversations") == 1 &&
              number(f, "max_positions") == number(image, "capacity") &&
              number(f, "max_tokens") == chunk_limit() &&
              !strcmp(str(need(f, "kv")), "f16") && !json_object_get_boolean(field(f, "batch")) &&
              !json_object_get_boolean(field(f, "digests")) && !field(f, "draft"),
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
    local_feedback = !range && json_object_get_boolean(field(f, "local_feedback_ack")) &&
                     json_object_get_boolean(field(f, "local_loop")) && (!mode || strcmp(mode, "relay"));
    if (local_feedback) {
        const char *report = getenv("YGARATY_C_REPORT");
        check(!report || !strcmp(report,"async") || !strcmp(report,"sync"), "YGARATY_C_REPORT expects async or sync");
        overlap_reports = !report || !strcmp(report,"async");
        printf("Token reporting: %s\n", overlap_reports ? "async" : "sync");
        stop_ids = json_object_get(need(f, "stop_ids"));
        const char *copy_mode = getenv("YGARATY_C_FEEDBACK_COPY");
        check(!copy_mode || !strcmp(copy_mode, "batched") || !strcmp(copy_mode, "separate"),
              "YGARATY_C_FEEDBACK_COPY expects batched or separate");
        batch_feedback_copy = !copy_mode || !strcmp(copy_mode, "batched");
    }
}
static void run_agent(const char *file, const char *link) {
    image = json_object_from_file(file);
    check(image && number(image, "format") == 1, "invalid local agent image");
    prepare_backend();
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
    J *assignment = need(admitted, "assignment");
    verify_assignment(assignment);
    configure_feedback(need(assignment, "fixture"));
    budget = (uint64_t)json_object_get_int64(need(need(assignment, "fixture"), "memory_budget_bytes"));
    json_object_put(admitted);
    double start = (double)time(NULL);
    load_stage();
    char status[256];
    snprintf(
        status, sizeof(status),
        "{\"loadMs\":%.0f,\"allocated\":%llu,\"peak\":%llu,\"downloadedBytes\":%llu,\"cachedBytes\":0}",
        (time(NULL) - start) * 1000, (unsigned long long)allocated, (unsigned long long)allocated,
        (unsigned long long)downloaded);
    json_object_put(post("ready", status));
    printf("Inference backend: standalone C %s on %s, layers [%u,%u), feedback=%s%s\n",
           backend_name, adapter_name, first_layer, last_layer, local_feedback ? "local" : "relay",
           local_feedback ? feedback_detail() : "");
    fflush(stdout);
    serve();
    json_object_put(post("leave", "{}"));
    worker[0] = 0;
    curl_slist_free_all(headers);
    curl_easy_cleanup(http);
    json_object_put(stop_ids);
    json_object_put(image);
    close_stage();
}
int main(int argc, char **argv) {
    gguf_dir = getenv("YGARATY_GGUF_DIR");
    if (argc == 6 && !strcmp(argv[1], "--gguf-dir")) {
        gguf_dir = argv[2];
        argv += 2;
        argc -= 2;
    }
    if (argc != 2 && argc != 4) {
        fprintf(stderr, "Usage: ygaraty-agent [--gguf-dir DIR] --check | --image FILE SESSION_LINK\n");
        return 2;
    }
    signal(SIGINT, stop);
    signal(SIGTERM, stop);
    open_device();
    if (argc == 2 && !strcmp(argv[1], "--check")) {
        probe();
    } else if (argc == 4 && !strcmp(argv[1], "--image"))
        run_agent(argv[2], argv[3]);
    else
        die("invalid arguments");
    close_device();
    return 0;
}
