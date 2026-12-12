// Optional zero-header WebRTC DataChannel P2P transport adapter for native C contributors.
// Dynamically loads libdatachannel (dlopen) when available at runtime and speaks the exact
// DO-40 (qwen35_peer.mjs / user_webrtc.md) coordinator signaling & SCTP piece protocol,
// interoperating directly with both native C workers and browser WebGPU contributors.

#include <dlfcn.h>
#include <stdbool.h>

typedef enum {
    YG_RTC_NEW = 0,
    YG_RTC_CONNECTING = 1,
    YG_RTC_CONNECTED = 2,
    YG_RTC_DISCONNECTED = 3,
    YG_RTC_FAILED = 4,
    YG_RTC_CLOSED = 5
} yg_rtcState;

typedef enum {
    YG_RTC_LOG_NONE = 0,
    YG_RTC_LOG_ERROR = 2
} yg_rtcLogLevel;

typedef enum {
    YG_RTC_TRANSPORT_ALL = 0,
    YG_RTC_TRANSPORT_RELAY = 1
} yg_rtcTransportPolicy;

typedef struct {
    const char **iceServers;
    int iceServersCount;
    const char *proxyServer;
    const char *bindAddress;
    int certificateType;
    yg_rtcTransportPolicy iceTransportPolicy;
    bool enableIceTcp;
    bool enableIceUdpMux;
    bool disableAutoNegotiation;
    bool forceMediaTransport;
    uint16_t portRangeBegin;
    uint16_t portRangeEnd;
    int mtu;
    int maxMessageSize;
} yg_rtcConfiguration;

typedef void (*yg_rtcLogCb)(yg_rtcLogLevel level, const char *message);
typedef void (*yg_rtcDescCb)(int pc, const char *sdp, const char *type, void *ptr);
typedef void (*yg_rtcCandCb)(int pc, const char *cand, const char *mid, void *ptr);
typedef void (*yg_rtcStateCb)(int pc, yg_rtcState state, void *ptr);
typedef void (*yg_rtcDcCb)(int pc, int dc, void *ptr);
typedef void (*yg_rtcOpenCb)(int id, void *ptr);
typedef void (*yg_rtcClosedCb)(int id, void *ptr);
typedef void (*yg_rtcMsgCb)(int id, const char *message, int size, void *ptr);

typedef struct {
    void *handle;
    int ready;
    void (*initLogger)(yg_rtcLogLevel, yg_rtcLogCb);
    void (*setUserPointer)(int, void *);
    int (*createPeerConnection)(const yg_rtcConfiguration *);
    int (*closePeerConnection)(int);
    int (*deletePeerConnection)(int);
    int (*setLocalDescriptionCallback)(int, yg_rtcDescCb);
    int (*setLocalCandidateCallback)(int, yg_rtcCandCb);
    int (*setStateChangeCallback)(int, yg_rtcStateCb);
    int (*setDataChannelCallback)(int, yg_rtcDcCb);
    int (*setLocalDescription)(int, const char *);
    int (*setRemoteDescription)(int, const char *, const char *);
    int (*addRemoteCandidate)(int, const char *, const char *);
    int (*createDataChannel)(int, const char *);
    int (*deleteDataChannel)(int);
    int (*setOpenCallback)(int, yg_rtcOpenCb);
    int (*setClosedCallback)(int, yg_rtcClosedCb);
    int (*setMessageCallback)(int, yg_rtcMsgCb);
    int (*sendMessage)(int, const char *, int);
    bool (*isOpen)(int);
    int (*getBufferedAmount)(int);
    int (*closeChannel)(int);
} YgRtcApi;

static YgRtcApi rtc_api;
static pthread_once_t rtc_once = PTHREAD_ONCE_INIT;

static void load_rtc_library(void) {
    if (getenv("YGARATY_DISABLE_WEBRTC"))
        return;
    const char *override_path = getenv("YGARATY_LIBDATACHANNEL");
    const char *candidates[] = {
        override_path,
        "libdatachannel.so",
        "libdatachannel.so.0.24",
        "libdatachannel.so.0",
        "libdatachannel.dylib",
        "/opt/homebrew/lib/libdatachannel.dylib",
        "/usr/local/lib/libdatachannel.dylib",
    };
    void *h = NULL;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        if (!candidates[i] || !candidates[i][0])
            continue;
        h = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h)
            break;
    }
    if (!h)
        return;
#define LOAD_SYM(FIELD, SYM) \
    do { \
        *(void **)(&rtc_api.FIELD) = dlsym(h, #SYM); \
        if (!rtc_api.FIELD) { dlclose(h); return; } \
    } while (0)
    LOAD_SYM(initLogger, rtcInitLogger);
    LOAD_SYM(setUserPointer, rtcSetUserPointer);
    LOAD_SYM(createPeerConnection, rtcCreatePeerConnection);
    LOAD_SYM(closePeerConnection, rtcClosePeerConnection);
    LOAD_SYM(deletePeerConnection, rtcDeletePeerConnection);
    LOAD_SYM(setLocalDescriptionCallback, rtcSetLocalDescriptionCallback);
    LOAD_SYM(setLocalCandidateCallback, rtcSetLocalCandidateCallback);
    LOAD_SYM(setStateChangeCallback, rtcSetStateChangeCallback);
    LOAD_SYM(setDataChannelCallback, rtcSetDataChannelCallback);
    LOAD_SYM(setLocalDescription, rtcSetLocalDescription);
    LOAD_SYM(setRemoteDescription, rtcSetRemoteDescription);
    LOAD_SYM(addRemoteCandidate, rtcAddRemoteCandidate);
    LOAD_SYM(createDataChannel, rtcCreateDataChannel);
    LOAD_SYM(deleteDataChannel, rtcDeleteDataChannel);
    LOAD_SYM(setOpenCallback, rtcSetOpenCallback);
    LOAD_SYM(setClosedCallback, rtcSetClosedCallback);
    LOAD_SYM(setMessageCallback, rtcSetMessageCallback);
    LOAD_SYM(sendMessage, rtcSendMessage);
    LOAD_SYM(isOpen, rtcIsOpen);
    LOAD_SYM(getBufferedAmount, rtcGetBufferedAmount);
    LOAD_SYM(closeChannel, rtcClose);
#undef LOAD_SYM
    rtc_api.handle = h;
    rtc_api.initLogger(YG_RTC_LOG_ERROR, NULL);
    rtc_api.ready = 1;
}

static int webrtc_available(void) {
    pthread_once(&rtc_once, load_rtc_library);
    return rtc_api.ready;
}

// Unified message queue fed by both HTTP /api/recv and WebRTC DataChannels.
typedef struct InboxNode {
    Reply reply;
    int from_peer;
    struct InboxNode *next;
} InboxNode;

static pthread_mutex_t inbox_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t inbox_cv = PTHREAD_COND_INITIALIZER;
static InboxNode *inbox_head, *inbox_tail;

static void inbox_push(Reply r, int from_peer) {
    InboxNode *node = array(1, sizeof(*node));
    node->reply = r;
    node->from_peer = from_peer;
    pthread_mutex_lock(&inbox_mu);
    if (inbox_tail)
        inbox_tail->next = node;
    else
        inbox_head = node;
    inbox_tail = node;
    pthread_cond_signal(&inbox_cv);
    pthread_mutex_unlock(&inbox_mu);
}

static int inbox_pop(Reply *out, int *from_peer, long wait_ms) {
    pthread_mutex_lock(&inbox_mu);
    if (!inbox_head && wait_ms > 0 && !stopping) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += wait_ms / 1000;
        ts.tv_nsec += (wait_ms % 1000) * 1000000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&inbox_cv, &inbox_mu, &ts);
    }
    InboxNode *node = inbox_head;
    if (node) {
        inbox_head = node->next;
        if (!inbox_head)
            inbox_tail = NULL;
    }
    pthread_mutex_unlock(&inbox_mu);
    if (!node)
        return 0;
    *out = node->reply;
    if (from_peer)
        *from_peer = node->from_peer;
    free(node);
    return 1;
}

#define YG_WEBRTC_PIECE (64 * 1024)
#define YG_WEBRTC_HEAD_PIECE (4 * 1024)
#define YG_WEBRTC_HEAD_BYTES (16 * 1024)
#define YG_WEBRTC_HIGH_WATER (4 * 1024 * 1024)
#define YG_WEBRTC_HEADER_MAX 2048

typedef struct UnackedMsg {
    uint64_t seq;
    char kind[32];
    J *meta;
    unsigned char *body;
    size_t bytes;
    int is_last_token;
    struct UnackedMsg *next;
} UnackedMsg;

typedef struct {
    int used;
    uint32_t peer_stage;
    int offerer;
    int pc;
    int dc;
    yg_rtcState state;
    int dc_open;
    int dead;
    int remote_set;
    int offer_dropped;
    uint64_t next_seq;
    uint64_t bytes_sent, bytes_received;
    uint64_t msgs_sent, msgs_received;
    uint32_t relinks;
    double made_ms;
    int opened_ms;
    // Pending incoming frame assembly on DataChannel callback thread
    J *rx_header;
    size_t rx_expected;
    size_t rx_at;
    unsigned char *rx_buf;
    // Pending remote ICE candidates before setRemoteDescription
    J *pending_cands;
    // Unacknowledged outbound frames for lossless relay fallback
    UnackedMsg *unacked_head, *unacked_tail;
} PeerLink;

static struct {
    int enabled;
    uint32_t my_stage;
    uint32_t num_stages;
    uint32_t prev_stage;
    uint32_t next_stage;
    size_t max_hidden_bytes;
    yg_rtcTransportPolicy policy;
    PeerLink links[2];
    size_t link_count;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    CURL *sig_post_http;
    CURL *sig_poll_http;
    CURL *recv_http;
    int sig_post_fresh;
    int sig_poll_fresh;
    int recv_fresh;
    pthread_mutex_t sig_post_mu;
    pthread_t sig_thread;
    pthread_t recv_thread;
    int threads_running;
    uint64_t last_rx_pseq;
} webrtc_ctx = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
    .sig_post_mu = PTHREAD_MUTEX_INITIALIZER,
};

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static CURL *new_webrtc_curl(void) {
    CURL *c = curl_easy_init();
    check(c != NULL, "webrtc curl init");
    const char *cert = getenv("YGARATY_LAN_CERT");
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, body);
    curl_easy_setopt(c, CURLOPT_HEADERFUNCTION, header);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 60L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(c, CURLOPT_TCP_KEEPALIVE, 1L);
    if (cert)
        curl_easy_setopt(c, CURLOPT_CAINFO, cert);
    return c;
}

static J *webrtc_post_json(const char *verb, const char *payload) {
    char *path = route(verb);
    pthread_mutex_lock(&webrtc_ctx.sig_post_mu);
    Reply r = request_with(webrtc_ctx.sig_post_http, &webrtc_ctx.sig_post_fresh,
                           path, payload, strlen(payload), 4u << 20);
    pthread_mutex_unlock(&webrtc_ctx.sig_post_mu);
    free(path);
    J *v = r.data ? json_tokener_parse((char *)r.data) : NULL;
    release(&r);
    return v;
}

static J *webrtc_get_json(const char *verb) {
    char *path = route(verb);
    pthread_mutex_lock(&webrtc_ctx.sig_post_mu);
    Reply r = request_with(webrtc_ctx.sig_post_http, &webrtc_ctx.sig_post_fresh,
                           path, NULL, 0, 4u << 20);
    pthread_mutex_unlock(&webrtc_ctx.sig_post_mu);
    free(path);
    J *v = r.data ? json_tokener_parse((char *)r.data) : NULL;
    release(&r);
    return v;
}

static void webrtc_send_signal(uint32_t to_stage, J *data_obj, int *out_delivered) {
    J *msg = json_object_new_object();
    json_object_object_add(msg, "to", json_object_new_int64(to_stage));
    json_object_object_add(msg, "data", data_obj);
    J *ans = webrtc_post_json("signal", json(msg));
    json_object_put(msg);
    if (out_delivered) {
        *out_delivered = 1;
        if (ans && field(ans, "delivered") && !json_object_get_boolean(field(ans, "delivered")))
            *out_delivered = 0;
    }
    if (ans)
        json_object_put(ans);
}

static PeerLink *find_peer_link(uint32_t stage) {
    for (size_t i = 0; i < webrtc_ctx.link_count; ++i) {
        if (webrtc_ctx.links[i].used && webrtc_ctx.links[i].peer_stage == stage)
            return &webrtc_ctx.links[i];
    }
    return NULL;
}

static void relay_fallback_send(const char *kind, J *meta, const void *data, size_t bytes,
                                int is_last_token, int resent) {
    J *m = NULL;
    json_object_deep_copy(meta, &m, NULL);
    if (!m)
        m = json_object_get(meta);
    if (is_last_token && resent)
        json_object_object_add(m, "resend", json_object_new_boolean(1));
    char *path = build_send_path(kind, m);
    json_object_put(m);
    pthread_mutex_lock(&webrtc_ctx.sig_post_mu);
    Reply r = request_with(webrtc_ctx.sig_post_http, &webrtc_ctx.sig_post_fresh,
                           path, data ? data : "", bytes, 1u << 20);
    pthread_mutex_unlock(&webrtc_ctx.sig_post_mu);
    release(&r);
    free(path);
}

static void retire_unacked_locked(PeerLink *link) {
    UnackedMsg *cur = link->unacked_head;
    link->unacked_head = link->unacked_tail = NULL;
    pthread_mutex_unlock(&webrtc_ctx.mu);
    while (cur) {
        UnackedMsg *next = cur->next;
        relay_fallback_send(cur->kind, cur->meta, cur->body, cur->bytes, cur->is_last_token, 1);
        json_object_put(cur->meta);
        free(cur->body);
        free(cur);
        cur = next;
    }
    pthread_mutex_lock(&webrtc_ctx.mu);
}

static void drop_link_locked(PeerLink *link) {
    if (!link || link->dead)
        return;
    link->dead = 1;
    link->dc_open = 0;
    int dc = link->dc;
    int pc = link->pc;
    link->dc = 0;
    link->pc = 0;
    if (link->rx_header) {
        json_object_put(link->rx_header);
        link->rx_header = NULL;
    }
    free(link->rx_buf);
    link->rx_buf = NULL;
    retire_unacked_locked(link);
    pthread_cond_broadcast(&webrtc_ctx.cv);
    pthread_mutex_unlock(&webrtc_ctx.mu);
    if (dc > 0) {
        rtc_api.closeChannel(dc);
        rtc_api.deleteDataChannel(dc);
    }
    if (pc > 0) {
        rtc_api.closePeerConnection(pc);
        rtc_api.deletePeerConnection(pc);
    }
    pthread_mutex_lock(&webrtc_ctx.mu);
}

static int peer_accepts(uint32_t peer, const char *kind, size_t *max_bytes) {
    if (peer != webrtc_ctx.prev_stage)
        return 0;
    if (webrtc_ctx.my_stage == 0) {
        if (!strcmp(kind, "token") || !strcmp(kind, "tokens")) {
            *max_bytes = 0;
            return 1;
        }
        return 0;
    }
    if (!strcmp(kind, "hidden") || !strcmp(kind, "hiddens")) {
        *max_bytes = webrtc_ctx.max_hidden_bytes;
        return 1;
    }
    return 0;
}

static void deliver_peer_frame(const char *kind, J *meta, unsigned char *buf, size_t n) {
    if (!strcmp(kind, "tokens")) {
        J *items = field(meta, "items");
        if (!items || !json_object_is_type(items, json_type_array)) {
            free(buf);
            return;
        }
        for (size_t i = 0; i < count(items); ++i) {
            J *it = item(items, i);
            J *m = NULL;
            json_object_deep_copy(it, &m, NULL);
            if (!m)
                continue;
            if (field(meta, "epoch"))
                json_object_object_add(m, "epoch", json_object_get(field(meta, "epoch")));
            if (field(meta, "turn") && !field(m, "turn"))
                json_object_object_add(m, "turn", json_object_get(field(meta, "turn")));
            if (field(meta, "generation") && !field(m, "generation"))
                json_object_object_add(m, "generation", json_object_get(field(meta, "generation")));
            Reply r = {.data = NULL, .n = 0, .meta = m, .status = 200};
            snprintf(r.kind, sizeof(r.kind), "token");
            inbox_push(r, 1);
        }
        free(buf);
        return;
    }
    J *m = NULL;
    json_object_deep_copy(meta, &m, NULL);
    Reply r = {.data = buf, .n = n, .meta = m, .status = 200};
    snprintf(r.kind, sizeof(r.kind), "%s", kind);
    inbox_push(r, 1);
}

static void on_dc_open(int dc, void *ptr) {
    PeerLink *link = ptr;
    pthread_mutex_lock(&webrtc_ctx.mu);
    if (!link->dead && link->dc == dc) {
        link->dc_open = 1;
        link->opened_ms = (int)(monotonic_ms() - link->made_ms + 0.5);
        pthread_cond_broadcast(&webrtc_ctx.cv);
    }
    pthread_mutex_unlock(&webrtc_ctx.mu);
}

static void on_dc_closed(int dc, void *ptr) {
    PeerLink *link = ptr;
    pthread_mutex_lock(&webrtc_ctx.mu);
    if (!link->dead && link->dc == dc)
        drop_link_locked(link);
    pthread_mutex_unlock(&webrtc_ctx.mu);
}

static void on_dc_message(int dc, const char *msg, int size, void *ptr) {
    PeerLink *link = ptr;
    pthread_mutex_lock(&webrtc_ctx.mu);
    if (link->dead || link->dc != dc) {
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return;
    }
    if (size < 0) {
        // Null-terminated text message (JSON header or ack).
        size_t slen = strlen(msg);
        if (link->rx_header != NULL || slen > YG_WEBRTC_HEADER_MAX) {
            drop_link_locked(link);
            pthread_mutex_unlock(&webrtc_ctx.mu);
            return;
        }
        J *h = json_tokener_parse(msg);
        if (!h || !json_object_is_type(h, json_type_object)) {
            if (h) json_object_put(h);
            drop_link_locked(link);
            pthread_mutex_unlock(&webrtc_ctx.mu);
            return;
        }
        J *ack = field(h, "a");
        if (ack && json_object_object_length(h) == 1 && json_object_is_type(ack, json_type_int)) {
            uint64_t a = (uint64_t)json_object_get_int64(ack);
            while (link->unacked_head && link->unacked_head->seq <= a) {
                UnackedMsg *u = link->unacked_head;
                link->unacked_head = u->next;
                if (!link->unacked_head)
                    link->unacked_tail = NULL;
                json_object_put(u->meta);
                free(u->body);
                free(u);
            }
            json_object_put(h);
            pthread_mutex_unlock(&webrtc_ctx.mu);
            return;
        }
        J *jk = field(h, "k"), *jm = field(h, "m"), *jn = field(h, "n");
        if (!jk || !json_object_is_type(jk, json_type_string) ||
            !jm || !json_object_is_type(jm, json_type_object) ||
            !jn || !json_object_is_type(jn, json_type_int)) {
            json_object_put(h);
            drop_link_locked(link);
            pthread_mutex_unlock(&webrtc_ctx.mu);
            return;
        }
        int64_t n_val = json_object_get_int64(jn);
        size_t max_b = 0;
        const char *k_str = json_object_get_string(jk);
        if (n_val < 0 || !peer_accepts(link->peer_stage, k_str, &max_b) || (size_t)n_val > max_b) {
            json_object_put(h);
            drop_link_locked(link);
            pthread_mutex_unlock(&webrtc_ctx.mu);
            return;
        }
        if (n_val == 0) {
            link->msgs_received++;
            uint64_t pseq = field(jm, "pseq") ? (uint64_t)json_object_get_int64(field(jm, "pseq")) : 0;
            int dup = (pseq > 0 && pseq <= webrtc_ctx.last_rx_pseq);
            if (pseq > webrtc_ctx.last_rx_pseq)
                webrtc_ctx.last_rx_pseq = pseq;
            pthread_mutex_unlock(&webrtc_ctx.mu);
            if (pseq > 0) {
                char ack_buf[64];
                snprintf(ack_buf, sizeof(ack_buf), "{\"a\":%llu}", (unsigned long long)pseq);
                rtc_api.sendMessage(dc, ack_buf, -1);
            }
            if (!dup)
                deliver_peer_frame(k_str, jm, NULL, 0);
            json_object_put(h);
            return;
        }
        link->rx_header = h;
        link->rx_expected = (size_t)n_val;
        link->rx_at = 0;
        link->rx_buf = array((size_t)n_val, 1);
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return;
    }
    // Binary body piece.
    if (!link->rx_header || link->rx_at + (size_t)size > link->rx_expected) {
        drop_link_locked(link);
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return;
    }
    memcpy(link->rx_buf + link->rx_at, msg, (size_t)size);
    link->rx_at += (size_t)size;
    link->bytes_received += (uint64_t)size;
    if (link->rx_at == link->rx_expected) {
        J *h = link->rx_header;
        unsigned char *buf = link->rx_buf;
        size_t total = link->rx_expected;
        link->rx_header = NULL;
        link->rx_buf = NULL;
        link->rx_expected = link->rx_at = 0;
        link->msgs_received++;
        J *jm = need(h, "m");
        const char *k_str = str(need(h, "k"));
        uint64_t pseq = field(jm, "pseq") ? (uint64_t)json_object_get_int64(field(jm, "pseq")) : 0;
        int dup = (pseq > 0 && pseq <= webrtc_ctx.last_rx_pseq);
        if (pseq > webrtc_ctx.last_rx_pseq)
            webrtc_ctx.last_rx_pseq = pseq;
        pthread_mutex_unlock(&webrtc_ctx.mu);
        if (pseq > 0) {
            char ack_buf[64];
            snprintf(ack_buf, sizeof(ack_buf), "{\"a\":%llu}", (unsigned long long)pseq);
            rtc_api.sendMessage(dc, ack_buf, -1);
        }
        if (!dup)
            deliver_peer_frame(k_str, jm, buf, total);
        else
            free(buf);
        json_object_put(h);
        return;
    }
    pthread_mutex_unlock(&webrtc_ctx.mu);
}

static void attach_dc_locked(PeerLink *link, int dc) {
    link->dc = dc;
    rtc_api.setUserPointer(dc, link);
    rtc_api.setOpenCallback(dc, on_dc_open);
    rtc_api.setClosedCallback(dc, on_dc_closed);
    rtc_api.setMessageCallback(dc, on_dc_message);
    if (rtc_api.isOpen(dc)) {
        link->dc_open = 1;
        link->opened_ms = (int)(monotonic_ms() - link->made_ms + 0.5);
        pthread_cond_broadcast(&webrtc_ctx.cv);
    }
}

static void on_pc_datachannel(int pc, int dc, void *ptr) {
    PeerLink *link = ptr;
    pthread_mutex_lock(&webrtc_ctx.mu);
    if (!link->dead && link->pc == pc)
        attach_dc_locked(link, dc);
    pthread_mutex_unlock(&webrtc_ctx.mu);
}

static void on_pc_state(int pc, yg_rtcState state, void *ptr) {
    PeerLink *link = ptr;
    pthread_mutex_lock(&webrtc_ctx.mu);
    if (!link->dead && link->pc == pc) {
        link->state = state;
        if (state == YG_RTC_DISCONNECTED || state == YG_RTC_FAILED || state == YG_RTC_CLOSED)
            drop_link_locked(link);
        else
            pthread_cond_broadcast(&webrtc_ctx.cv);
    }
    pthread_mutex_unlock(&webrtc_ctx.mu);
}

static void on_pc_description(int pc, const char *sdp, const char *type, void *ptr) {
    PeerLink *link = ptr;
    uint32_t peer = 0;
    pthread_mutex_lock(&webrtc_ctx.mu);
    if (link->dead || link->pc != pc) {
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return;
    }
    peer = link->peer_stage;
    pthread_mutex_unlock(&webrtc_ctx.mu);

    J *sdp_obj = json_object_new_object();
    json_object_object_add(sdp_obj, "type", json_object_new_string(type));
    json_object_object_add(sdp_obj, "sdp", json_object_new_string(sdp));
    J *data_obj = json_object_new_object();
    json_object_object_add(data_obj, "sdp", sdp_obj);
    int delivered = 1;
    webrtc_send_signal(peer, data_obj, &delivered);
    if (!strcmp(type, "offer") && !delivered) {
        pthread_mutex_lock(&webrtc_ctx.mu);
        if (!link->dead && link->pc == pc)
            link->offer_dropped = 1;
        pthread_mutex_unlock(&webrtc_ctx.mu);
    }
}

static void on_pc_candidate(int pc, const char *cand, const char *mid, void *ptr) {
    PeerLink *link = ptr;
    uint32_t peer = 0;
    pthread_mutex_lock(&webrtc_ctx.mu);
    if (link->dead || link->pc != pc) {
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return;
    }
    peer = link->peer_stage;
    pthread_mutex_unlock(&webrtc_ctx.mu);

    const char *clean = cand ? cand : "";
    if (!strncmp(clean, "a=", 2))
        clean += 2;
    J *c_obj = json_object_new_object();
    json_object_object_add(c_obj, "candidate", json_object_new_string(clean));
    if (mid)
        json_object_object_add(c_obj, "sdpMid", json_object_new_string(mid));
    J *data_obj = json_object_new_object();
    json_object_object_add(data_obj, "candidate", c_obj);
    webrtc_send_signal(peer, data_obj, NULL);
}

static size_t build_ice_uris(J *ice_list, char **uris, size_t max_uris) {
    if (!ice_list || !json_object_is_type(ice_list, json_type_array))
        return 0;
    size_t out = 0;
    for (size_t i = 0; i < count(ice_list) && out < max_uris; ++i) {
        J *entry = item(ice_list, i);
        J *urls = field(entry, "urls");
        const char *user = field(entry, "username") ? json_object_get_string(field(entry, "username")) : NULL;
        const char *cred = field(entry, "credential") ? json_object_get_string(field(entry, "credential")) : NULL;
        size_t n_urls = (urls && json_object_is_type(urls, json_type_array)) ? count(urls) : (urls ? 1 : 0);
        for (size_t j = 0; j < n_urls && out < max_uris; ++j) {
            const char *u = json_object_is_type(urls, json_type_array)
                                ? json_object_get_string(item(urls, j))
                                : json_object_get_string(urls);
            if (!u)
                continue;
            const char *colon = strchr(u, ':');
            if (user && cred && colon && (!strncmp(u, "turn:", 5) || !strncmp(u, "turns:", 6))) {
                char *eu = curl_easy_escape(webrtc_ctx.sig_post_http, user, 0);
                char *ep = curl_easy_escape(webrtc_ctx.sig_post_http, cred, 0);
                char *formatted = NULL;
                if (eu && ep && asprintf(&formatted, "%.*s:%s:%s@%s",
                                         (int)(colon - u), u, eu, ep, colon + 1) > 0) {
                    uris[out++] = formatted;
                }
                if (eu) curl_free(eu);
                if (ep) curl_free(ep);
            } else {
                uris[out++] = strdup(u);
            }
        }
    }
    return out;
}

static void open_peer_link(PeerLink *link, int make_offer) {
    J *ice_resp = webrtc_get_json("ice");
    char *ice_uris[16] = {0};
    size_t ice_count = build_ice_uris(ice_resp ? field(ice_resp, "ice") : NULL, ice_uris, 16);
    if (ice_resp)
        json_object_put(ice_resp);

    pthread_mutex_lock(&webrtc_ctx.mu);
    if (link->pc > 0 && !link->dead)
        drop_link_locked(link);
    link->dead = 0;
    link->dc_open = 0;
    link->remote_set = 0;
    link->offer_dropped = 0;
    link->state = YG_RTC_NEW;
    link->made_ms = monotonic_ms();
    link->opened_ms = -1;
    if (link->pending_cands)
        json_object_put(link->pending_cands);
    link->pending_cands = json_object_new_array();

    yg_rtcConfiguration cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.iceServers = (const char **)ice_uris;
    cfg.iceServersCount = (int)ice_count;
    cfg.iceTransportPolicy = webrtc_ctx.policy;
    cfg.disableAutoNegotiation = true;
    cfg.maxMessageSize = 256 * 1024;

    int pc = rtc_api.createPeerConnection(&cfg);
    for (size_t i = 0; i < ice_count; ++i)
        free(ice_uris[i]);
    if (pc <= 0) {
        link->dead = 1;
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return;
    }
    link->pc = pc;
    rtc_api.setUserPointer(pc, link);
    rtc_api.setLocalDescriptionCallback(pc, on_pc_description);
    rtc_api.setLocalCandidateCallback(pc, on_pc_candidate);
    rtc_api.setStateChangeCallback(pc, on_pc_state);
    if (link->offerer) {
        int dc = rtc_api.createDataChannel(pc, "hidden");
        if (dc > 0)
            attach_dc_locked(link, dc);
    } else {
        rtc_api.setDataChannelCallback(pc, on_pc_datachannel);
    }
    pthread_mutex_unlock(&webrtc_ctx.mu);

    if (make_offer && link->offerer)
        rtc_api.setLocalDescription(pc, "offer");
}

static void handle_signal_item(J *item_obj) {
    if (!field(item_obj, "sender") || !field(item_obj, "data"))
        return;
    uint32_t sender = number(item_obj, "sender");
    PeerLink *link = find_peer_link(sender);
    if (!link)
        return;
    J *data = need(item_obj, "data");
    J *sdp = field(data, "sdp");
    J *cand = field(data, "candidate");
    if (sdp) {
        const char *type = str(need(sdp, "type"));
        const char *sdp_str = str(need(sdp, "sdp"));
        pthread_mutex_lock(&webrtc_ctx.mu);
        int need_reopen = (!strcmp(type, "offer") && (link->dead || link->pc <= 0 || link->remote_set));
        if (need_reopen)
            link->relinks++;
        pthread_mutex_unlock(&webrtc_ctx.mu);
        if (need_reopen)
            open_peer_link(link, 0);

        pthread_mutex_lock(&webrtc_ctx.mu);
        int pc = (!link->dead) ? link->pc : 0;
        J *flushed = NULL;
        if (pc > 0) {
            link->remote_set = 1;
            flushed = link->pending_cands;
            link->pending_cands = json_object_new_array();
        }
        pthread_mutex_unlock(&webrtc_ctx.mu);
        if (pc > 0) {
            rtc_api.setRemoteDescription(pc, sdp_str, type);
            for (size_t i = 0; flushed && i < count(flushed); ++i) {
                J *c = item(flushed, i);
                const char *cs = str(need(c, "candidate"));
                const char *mid = field(c, "sdpMid") && !json_object_is_type(field(c, "sdpMid"), json_type_null)
                                      ? json_object_get_string(field(c, "sdpMid"))
                                      : NULL;
                if (cs[0])
                    rtc_api.addRemoteCandidate(pc, cs, mid);
            }
            if (!strcmp(type, "offer"))
                rtc_api.setLocalDescription(pc, "answer");
        }
        if (flushed)
            json_object_put(flushed);
    } else if (cand) {
        const char *cs = str(need(cand, "candidate"));
        const char *mid = field(cand, "sdpMid") && !json_object_is_type(field(cand, "sdpMid"), json_type_null)
                              ? json_object_get_string(field(cand, "sdpMid"))
                              : NULL;
        pthread_mutex_lock(&webrtc_ctx.mu);
        if (!link->dead && link->pc > 0) {
            if (link->remote_set) {
                int pc = link->pc;
                pthread_mutex_unlock(&webrtc_ctx.mu);
                if (cs[0])
                    rtc_api.addRemoteCandidate(pc, cs, mid);
                return;
            } else if (link->pending_cands && count(link->pending_cands) < 64) {
                json_object_array_add(link->pending_cands, json_object_get(cand));
            }
        }
        pthread_mutex_unlock(&webrtc_ctx.mu);
    }
}

static void *signal_poll_loop(void *arg) {
    (void)arg;
    char *path = route("signal");
    while (!stopping && webrtc_ctx.enabled) {
        Reply r = request_with(webrtc_ctx.sig_poll_http, &webrtc_ctx.sig_poll_fresh,
                               path, NULL, 0, 4u << 20);
        if (r.status == 200 && r.data) {
            J *items = json_tokener_parse((char *)r.data);
            if (items && json_object_is_type(items, json_type_array)) {
                for (size_t i = 0; i < count(items); ++i)
                    handle_signal_item(item(items, i));
            }
            if (items)
                json_object_put(items);
        } else if (r.status != 204) {
            struct timespec ts = {.tv_sec = 0, .tv_nsec = 200000000L};
            nanosleep(&ts, NULL);
        }
        release(&r);
    }
    free(path);
    return NULL;
}

static void *http_recv_loop(void *arg) {
    (void)arg;
    char *path = route("recv");
    size_t limit = first_layer ? chunk_limit() * hidden_row_bytes
                               : number(image, "capacity") * sizeof(uint32_t);
    while (!stopping && webrtc_ctx.enabled) {
        Reply r = request_with(webrtc_ctx.recv_http, &webrtc_ctx.recv_fresh, path, NULL, 0, limit);
        if (r.status == 204) {
            release(&r);
            continue;
        }
        int is_stop = !strcmp(r.kind, "stop");
        inbox_push(r, 0);
        if (is_stop)
            break;
    }
    free(path);
    return NULL;
}

static void webrtc_start(J *assignment) {
    J *f = need(assignment, "fixture");
    if (strcmp(str(need(f, "route")), "webrtc") != 0 || number(f, "stages") <= 1)
        return;
    check(webrtc_available(), "WebRTC route requested without libdatachannel");
    uint32_t stages = number(f, "stages");
    uint32_t my_stage = number(need(assignment, "assignment"), "stage");
    webrtc_ctx.enabled = 1;
    webrtc_ctx.my_stage = my_stage;
    webrtc_ctx.num_stages = stages;
    webrtc_ctx.prev_stage = (my_stage + stages - 1) % stages;
    webrtc_ctx.next_stage = (my_stage + 1) % stages;
    webrtc_ctx.max_hidden_bytes = (size_t)chunk_limit() * hidden_row_bytes;
    const char *pol = field(f, "ice_policy") ? str(field(f, "ice_policy")) : "all";
    webrtc_ctx.policy = !strcmp(pol, "relay") ? YG_RTC_TRANSPORT_RELAY : YG_RTC_TRANSPORT_ALL;
    webrtc_ctx.sig_post_http = new_webrtc_curl();
    webrtc_ctx.sig_poll_http = new_webrtc_curl();
    webrtc_ctx.recv_http = new_webrtc_curl();

    webrtc_ctx.link_count = 0;
    if (stages > 1) {
        uint32_t p0 = webrtc_ctx.next_stage;
        uint32_t p1 = webrtc_ctx.prev_stage;
        uint32_t peers[2] = {p0, p1};
        size_t n_peers = (p0 == p1) ? 1 : 2;
        for (size_t i = 0; i < n_peers; ++i) {
            if (peers[i] == my_stage)
                continue;
            PeerLink *l = &webrtc_ctx.links[webrtc_ctx.link_count++];
            memset(l, 0, sizeof(*l));
            l->used = 1;
            l->peer_stage = peers[i];
            l->offerer = (my_stage < peers[i]);
            open_peer_link(l, 0);
        }
    }
    webrtc_ctx.threads_running = 1;
    check(pthread_create(&webrtc_ctx.sig_thread, NULL, signal_poll_loop, NULL) == 0, "start signal thread");
    check(pthread_create(&webrtc_ctx.recv_thread, NULL, http_recv_loop, NULL) == 0, "start recv thread");
    for (size_t i = 0; i < webrtc_ctx.link_count; ++i) {
        PeerLink *l = &webrtc_ctx.links[i];
        if (l->offerer && l->pc > 0)
            rtc_api.setLocalDescription(l->pc, "offer");
    }
}

static J *webrtc_stats_json(void) {
    const char *state_names[] = {"new", "connecting", "connected", "disconnected", "failed", "closed"};
    J *arr = json_object_new_array();
    pthread_mutex_lock(&webrtc_ctx.mu);
    for (size_t i = 0; i < webrtc_ctx.link_count; ++i) {
        PeerLink *l = &webrtc_ctx.links[i];
        J *e = json_object_new_object();
        int open = (!l->dead && l->dc_open && l->state == YG_RTC_CONNECTED);
        json_object_object_add(e, "peer", json_object_new_int64(l->peer_stage));
        json_object_object_add(e, "open", json_object_new_boolean(open));
        int st = (l->state >= 0 && l->state <= 5) ? (int)l->state : 5;
        json_object_object_add(e, "state", json_object_new_string(state_names[st]));
        json_object_object_add(e, "bytesSent", json_object_new_int64((int64_t)l->bytes_sent));
        json_object_object_add(e, "bytesReceived", json_object_new_int64((int64_t)l->bytes_received));
        json_object_object_add(e, "messagesSent", json_object_new_int64((int64_t)l->msgs_sent));
        json_object_object_add(e, "messagesReceived", json_object_new_int64((int64_t)l->msgs_received));
        json_object_object_add(e, "relinks", json_object_new_int64(l->relinks));
        if (l->opened_ms >= 0)
            json_object_object_add(e, "openedMs", json_object_new_int64(l->opened_ms));
        json_object_array_add(arr, e);
    }
    pthread_mutex_unlock(&webrtc_ctx.mu);
    return arr;
}

static void webrtc_on_go(void) {
    if (!webrtc_ctx.enabled || webrtc_ctx.link_count == 0)
        return;
    // Re-offer any link whose initial offer arrived before the peer joined (DO-43).
    for (size_t i = 0; i < webrtc_ctx.link_count; ++i) {
        PeerLink *l = &webrtc_ctx.links[i];
        pthread_mutex_lock(&webrtc_ctx.mu);
        int reoffer = (l->offerer && l->offer_dropped && !l->remote_set && !l->dc_open);
        pthread_mutex_unlock(&webrtc_ctx.mu);
        if (reoffer)
            open_peer_link(l, 1);
    }
    double deadline = monotonic_ms() + 15000.0;
    pthread_mutex_lock(&webrtc_ctx.mu);
    while (!stopping) {
        int all_open = 1;
        for (size_t i = 0; i < webrtc_ctx.link_count; ++i) {
            PeerLink *l = &webrtc_ctx.links[i];
            if (l->dead || !l->dc_open || l->state != YG_RTC_CONNECTED)
                all_open = 0;
        }
        if (all_open || monotonic_ms() >= deadline)
            break;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 50000000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_cond_timedwait(&webrtc_ctx.cv, &webrtc_ctx.mu, &ts);
    }
    for (size_t i = 0; i < webrtc_ctx.link_count; ++i) {
        PeerLink *l = &webrtc_ctx.links[i];
        if (!l->dead && (!l->dc_open || l->state != YG_RTC_CONNECTED))
            drop_link_locked(l);
    }
    pthread_mutex_unlock(&webrtc_ctx.mu);

    J *route_msg = json_object_new_object();
    json_object_object_add(route_msg, "links", webrtc_stats_json());
    J *ans = webrtc_post_json("route", json(route_msg));
    if (ans)
        json_object_put(ans);
    json_object_put(route_msg);
}

static void webrtc_unlink(uint32_t peer) {
    PeerLink *l = find_peer_link(peer);
    if (!l)
        return;
    pthread_mutex_lock(&webrtc_ctx.mu);
    drop_link_locked(l);
    pthread_mutex_unlock(&webrtc_ctx.mu);
}

static void webrtc_relink(uint32_t peer) {
    PeerLink *l = find_peer_link(peer);
    if (!l)
        return;
    pthread_mutex_lock(&webrtc_ctx.mu);
    int already = (!l->dead && (l->remote_set || l->dc_open));
    if (!already)
        l->relinks++;
    pthread_mutex_unlock(&webrtc_ctx.mu);
    if (!already)
        open_peer_link(l, 1);
}

// Send to a ring neighbour over WebRTC DataChannel if open; returns 1 if sent directly on DataChannel,
// or 0 if the link is unavailable (leaving `pseq_out` stamped on `meta` for coordinator relay).
static int webrtc_try_send(uint32_t peer, const char *kind, J *meta, const void *data, size_t bytes,
                           int is_last_token, uint64_t *pseq_out) {
    PeerLink *l = find_peer_link(peer);
    if (!l)
        return 0;
    pthread_mutex_lock(&webrtc_ctx.mu);
    uint64_t seq = ++l->next_seq;
    if (pseq_out)
        *pseq_out = seq;
    json_object_object_add(meta, "pseq", json_object_new_int64((int64_t)seq));
    if (l->dead || !l->dc_open || l->state != YG_RTC_CONNECTED || l->dc <= 0) {
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return 0;
    }
    int dc = l->dc;
    if (rtc_api.getBufferedAmount(dc) > YG_WEBRTC_HIGH_WATER) {
        drop_link_locked(l);
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return 0;
    }
    J *hdr = json_object_new_object();
    json_object_object_add(hdr, "k", json_object_new_string(kind));
    json_object_object_add(hdr, "m", json_object_get(meta));
    json_object_object_add(hdr, "n", json_object_new_int64((int64_t)bytes));
    const char *hdr_str = json(hdr);
    int ok = (rtc_api.sendMessage(dc, hdr_str, -1) >= 0);
    json_object_put(hdr);

    const char *ptr = (const char *)data;
    for (size_t at = 0; ok && at < bytes;) {
        size_t lim = (at < YG_WEBRTC_HEAD_BYTES) ? YG_WEBRTC_HEAD_PIECE : YG_WEBRTC_PIECE;
        size_t sz = (bytes - at < lim) ? (bytes - at) : lim;
        if (rtc_api.sendMessage(dc, ptr + at, (int)sz) < 0)
            ok = 0;
        at += sz;
    }
    if (!ok) {
        drop_link_locked(l);
        pthread_mutex_unlock(&webrtc_ctx.mu);
        return 0;
    }
    l->bytes_sent += bytes;
    l->msgs_sent++;
    UnackedMsg *u = array(1, sizeof(*u));
    u->seq = seq;
    snprintf(u->kind, sizeof(u->kind), "%s", kind);
    json_object_deep_copy(meta, &u->meta, NULL);
    if (bytes > 0) {
        u->body = array(bytes, 1);
        memcpy(u->body, data, bytes);
        u->bytes = bytes;
    }
    u->is_last_token = is_last_token;
    if (l->unacked_tail)
        l->unacked_tail->next = u;
    else
        l->unacked_head = u;
    l->unacked_tail = u;
    pthread_mutex_unlock(&webrtc_ctx.mu);
    return 1;
}

static void webrtc_stop(void) {
    if (!webrtc_ctx.enabled)
        return;
    webrtc_ctx.enabled = 0;
    pthread_mutex_lock(&webrtc_ctx.mu);
    for (size_t i = 0; i < webrtc_ctx.link_count; ++i)
        drop_link_locked(&webrtc_ctx.links[i]);
    pthread_mutex_unlock(&webrtc_ctx.mu);
    if (webrtc_ctx.threads_running) {
        pthread_join(webrtc_ctx.sig_thread, NULL);
        pthread_join(webrtc_ctx.recv_thread, NULL);
        webrtc_ctx.threads_running = 0;
    }
    if (webrtc_ctx.sig_post_http)
        curl_easy_cleanup(webrtc_ctx.sig_post_http);
    if (webrtc_ctx.sig_poll_http)
        curl_easy_cleanup(webrtc_ctx.sig_poll_http);
    if (webrtc_ctx.recv_http)
        curl_easy_cleanup(webrtc_ctx.recv_http);
}
