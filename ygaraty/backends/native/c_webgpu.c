// Native execution of a lowered stage command stream. ABI uses opaque contexts
// and context-local integer resource IDs, never addresses supplied by a plan.
#include "c_webgpu.h"
#include <webgpu/wgpu.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <time.h>
#endif

typedef struct {
    void **slots;
    uint32_t capacity, next;
} Table;

static uint32_t put(Table *t, void *value) {
    if (!value) return 0;
    if (!t->next) t->next = 1;
    while (t->next < t->capacity && t->slots[t->next]) t->next++;
    if (t->next == t->capacity || !t->capacity) {
        uint32_t cap = t->capacity ? t->capacity * 2 : 64;
        if (cap <= t->capacity) return 0;
        void **p = realloc(t->slots, (size_t)cap * sizeof(*p));
        if (!p) return 0;
        memset(p + t->capacity, 0, (cap - t->capacity) * sizeof(*p));
        t->slots = p;
        t->capacity = cap;
    }
    uint32_t id = t->next++;
    t->slots[id] = value;
    return id;
}
static void *get(Table *t, uint32_t id) {
    return id < t->capacity ? t->slots[id] : NULL;
}
static void forget(Table *t, uint32_t id) {
    t->slots[id] = NULL;
    if (id < t->next) t->next = id;
}

typedef struct {
    WGPUComputePipeline pipeline;
    WGPUBindGroup group;
} Binding;

struct Stage {
    WGPUInstance instance;
    WGPUAdapter adapter;
    WGPUDevice device;
    WGPUQueue queue;
    Table buffers, pipelines, bindings;
    WGPUQuerySet timer;
    WGPUBuffer resolve, timestamps;
    WGPULimits limits;
    char name[256];
    atomic_bool failed;
};

static void message(WGPUStringView msg) {
    fprintf(stderr, "C WebGPU: %.*s\n", (int)msg.length, msg.data ? msg.data : "");
}
static void adapter_cb(WGPURequestAdapterStatus status, WGPUAdapter a, WGPUStringView msg, void *ctx, void *unused) {
    (void)unused;
    if (status == WGPURequestAdapterStatus_Success) ((Stage *)ctx)->adapter = a;
    else message(msg);
}
static void device_cb(WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView msg, void *ctx, void *unused) {
    (void)unused;
    if (status == WGPURequestDeviceStatus_Success) ((Stage *)ctx)->device = d;
    else message(msg);
}
static void error_cb(WGPUDevice const *d, WGPUErrorType type, WGPUStringView msg, void *ctx, void *unused) {
    (void)d; (void)type; (void)unused;
    atomic_store(&((Stage *)ctx)->failed, true);
    message(msg);
}
static WGPUBuffer buffer(Stage *s, uint64_t size, WGPUBufferUsage usage) {
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = size;
    d.usage = usage;
    return wgpuDeviceCreateBuffer(s->device, &d);
}

void yg_close(Stage *s);
Stage *yg_open(void) {
    Stage *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->instance = wgpuCreateInstance(NULL);
    if (!s->instance) goto fail;
    WGPURequestAdapterOptions opts = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    opts.powerPreference = WGPUPowerPreference_HighPerformance;
#ifdef __APPLE__
    opts.backendType = WGPUBackendType_Metal;
#else
    opts.backendType = WGPUBackendType_Vulkan;
#endif
    WGPURequestAdapterCallbackInfo ac = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    ac.mode = WGPUCallbackMode_AllowSpontaneous;
    ac.callback = adapter_cb; ac.userdata1 = s;
    wgpuInstanceRequestAdapter(s->instance, &opts, ac);
    if (!s->adapter) goto fail; // wgpu-native completes device selection inline
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(s->adapter, &info) != WGPUStatus_Success) goto fail;
    snprintf(s->name, sizeof(s->name), "%.*s", (int)info.device.length, info.device.data);
    int hardware = info.adapterType != WGPUAdapterType_CPU && info.backendType == opts.backendType;
    wgpuAdapterInfoFreeMembers(info);
    if (!hardware) goto fail;
    s->limits = (WGPULimits)WGPU_LIMITS_INIT;
    if (wgpuAdapterGetLimits(s->adapter, &s->limits) != WGPUStatus_Success) goto fail;
    WGPUDeviceDescriptor desc = WGPU_DEVICE_DESCRIPTOR_INIT;
    desc.requiredLimits = &s->limits;
    WGPUFeatureName timestamp = WGPUFeatureName_TimestampQuery;
    if (wgpuAdapterHasFeature(s->adapter, timestamp)) {
        desc.requiredFeatures = &timestamp;
        desc.requiredFeatureCount = 1;
    }
    desc.uncapturedErrorCallbackInfo.callback = error_cb;
    desc.uncapturedErrorCallbackInfo.userdata1 = s;
    WGPURequestDeviceCallbackInfo dc = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dc.mode = WGPUCallbackMode_AllowSpontaneous;
    dc.callback = device_cb; dc.userdata1 = s;
    wgpuAdapterRequestDevice(s->adapter, &desc, dc);
    if (!s->device) goto fail;
    s->queue = wgpuDeviceGetQueue(s->device);
    if (desc.requiredFeatureCount) {
        WGPUQuerySetDescriptor q = WGPU_QUERY_SET_DESCRIPTOR_INIT;
        q.type = WGPUQueryType_Timestamp; q.count = 2;
        s->timer = wgpuDeviceCreateQuerySet(s->device, &q);
        s->resolve = buffer(s, 16, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
        s->timestamps = buffer(s, 16, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    }
    if (!s->failed) return s;
fail:
    yg_close(s);
    return NULL;
}
void yg_name(Stage *s, char out[256]) { memcpy(out, s->name, 256); }
void yg_limits(Stage *s, uint64_t out[6]) {
    out[0] = s->limits.maxBufferSize; out[1] = s->limits.maxStorageBufferBindingSize;
    out[2] = s->limits.maxStorageBuffersPerShaderStage;
    out[3] = s->limits.maxComputeWorkgroupStorageSize;
    out[4] = s->limits.maxComputeInvocationsPerWorkgroup; out[5] = s->timer != NULL;
}
uint32_t yg_buffer(Stage *s, uint32_t size, uint32_t usage) {
    WGPUBuffer b = buffer(s, size, usage);
    uint32_t id = put(&s->buffers, b);
    if (!id && b) wgpuBufferRelease(b);
    return s->failed ? 0 : id;
}
void yg_release_buffer(Stage *s, uint32_t id) {
    WGPUBuffer b = get(&s->buffers, id);
    if (b) {
        wgpuBufferDestroy(b); wgpuBufferRelease(b);
        forget(&s->buffers, id);
    }
}
int yg_write(Stage *s, uint32_t id, uint32_t offset, const void *data, uint32_t bytes) {
    WGPUBuffer b = get(&s->buffers, id);
    if (!b || (uint64_t)offset + bytes > wgpuBufferGetSize(b)) return 0;
    wgpuQueueWriteBuffer(s->queue, b, offset, data, bytes);
    return !s->failed;
}
uint32_t yg_pipeline(Stage *s, const char *code, uint32_t bytes) {
    WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code = (WGPUStringView){code, bytes};
    WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    md.nextInChain = &src.chain;
    WGPUShaderModule module = wgpuDeviceCreateShaderModule(s->device, &md);
    if (!module) return 0;
    WGPUComputePipelineDescriptor pd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    pd.compute.module = module;
    pd.compute.entryPoint = (WGPUStringView){"main", 4};
    WGPUComputePipeline p = s->failed ? NULL : wgpuDeviceCreateComputePipeline(s->device, &pd);
    wgpuShaderModuleRelease(module);
    uint32_t id = put(&s->pipelines, p);
    if (!id && p) wgpuComputePipelineRelease(p);
    return s->failed ? 0 : id;
}
uint32_t yg_bind(Stage *s, uint32_t pipeline, const uint32_t *triples, uint32_t count) {
    WGPUComputePipeline p = get(&s->pipelines, pipeline);
    WGPUBindGroupEntry entries[32];
    if (!p || !count || count > 32) return 0;
    for (uint32_t i = 0; i < count; i++) {
        entries[i] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
        entries[i].binding = i;
        entries[i].buffer = get(&s->buffers, triples[3*i]);
        entries[i].offset = triples[3*i+1];
        entries[i].size = triples[3*i+2];
        if (!entries[i].buffer) return 0;
    }
    Binding *b = calloc(1, sizeof(*b));
    if (!b) return 0;
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.layout = wgpuComputePipelineGetBindGroupLayout(p, 0);
    d.entries = entries; d.entryCount = count;
    b->pipeline = p; b->group = wgpuDeviceCreateBindGroup(s->device, &d);
    wgpuBindGroupLayoutRelease(d.layout);
    uint32_t id = b->group ? put(&s->bindings, b) : 0;
    if (!id) { if (b->group) wgpuBindGroupRelease(b->group); free(b); }
    return s->failed ? 0 : id;
}
void yg_release_bind(Stage *s, uint32_t id) {
    Binding *b = get(&s->bindings, id);
    if (b) { wgpuBindGroupRelease(b->group); free(b); forget(&s->bindings, id); }
}
static void mapped(WGPUMapAsyncStatus status, WGPUStringView msg, void *user, void *unused) {
    (void)unused;
    *(int *)user = status == WGPUMapAsyncStatus_Success;
    if (!*(int *)user) message(msg);
}
static int read_mapped(Stage *s, WGPUBuffer b, void *dst, uint32_t size, bool short_wait) {
    int ok = -1;
    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.callback = mapped; cb.userdata1 = &ok; cb.mode = WGPUCallbackMode_AllowProcessEvents;
    wgpuBufferMapAsync(b, WGPUMapMode_Read, 0, size, cb);
#ifdef __APPLE__
    // wgpu-native Metal's blocking fence checks at millisecond intervals.
    // Yield between short polls for the latency-sensitive router handoff.
    if (short_wait) {
        const uint64_t deadline = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + 4000000;
        const struct timespec pause = { .tv_nsec = 50000 };
        do {
            wgpuDevicePoll(s->device, false, NULL);
            if (ok >= 0 || clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= deadline) break;
            nanosleep(&pause, NULL);
        } while (true);
    }
#else
    (void)short_wait;
#endif
    if (ok < 0) wgpuDevicePoll(s->device, true, NULL);
    if (ok != 1) return 0;
    const void *ptr = wgpuBufferGetConstMappedRange(b, 0, size);
    if (ptr) memcpy(dst, ptr, size);
    wgpuBufferUnmap(b);
    return ptr && !s->failed;
}
int yg_map_handoff(Stage *s, uint32_t id, void *out, uint32_t bytes) {
    WGPUBuffer b = get(&s->buffers, id);
    return b && bytes <= wgpuBufferGetSize(b) && read_mapped(s,b,out,bytes,true);
}
int yg_map(Stage *s, uint32_t id, void *out, uint32_t bytes) {
    WGPUBuffer b = get(&s->buffers, id);
    return b && bytes <= wgpuBufferGetSize(b) && read_mapped(s,b,out,bytes,false);
}
int yg_wait(Stage *s) { wgpuDevicePoll(s->device, true, NULL); return !s->failed; }

// Each six-word instruction is a dispatch (0, binding, x, y, z, 0),
// copy (1, src, dst, srcOffset, dstOffset, bytes), or clear (2, dst, offset, bytes, 0, 0).
int yg_execute(Stage *s, const uint32_t *words, uint32_t count, int timed, double *ms) {
    if (s->failed || (timed && !s->timer)) return 0;
    WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(s->device, NULL);
    WGPUComputePassEncoder pass = NULL;
    WGPUComputePipeline last = NULL;
    int started = 0, ok = 1;
    for (uint32_t i = 0; i < count && ok; i++) {
        const uint32_t *w = words + 6*(size_t)i;
        if (w[0] == 0) {
            Binding *b = get(&s->bindings,w[1]);
            if (!b) { ok = 0; break; }
            if (!pass) {
                if (timed && started) { ok = 0; break; }
                WGPUPassTimestampWrites ts = WGPU_PASS_TIMESTAMP_WRITES_INIT;
                ts.querySet = s->timer; ts.beginningOfPassWriteIndex = 0; ts.endOfPassWriteIndex = 1;
                WGPUComputePassDescriptor pd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
                if (timed) pd.timestampWrites = &ts;
                pass = wgpuCommandEncoderBeginComputePass(e,&pd); started = 1;
            }
            if (last != b->pipeline) wgpuComputePassEncoderSetPipeline(pass,b->pipeline);
            last = b->pipeline;
            wgpuComputePassEncoderSetBindGroup(pass,0,b->group,0,NULL);
            wgpuComputePassEncoderDispatchWorkgroups(pass,w[2],w[3],w[4]);
        } else {
            if (pass) {
                wgpuComputePassEncoderEnd(pass); wgpuComputePassEncoderRelease(pass);
                pass = NULL; last = NULL;
            }
            WGPUBuffer b = get(&s->buffers,w[1]);
            if (!b) { ok = 0; break; }
            if (w[0] == 1) {
                WGPUBuffer dst = get(&s->buffers,w[2]);
                if (!dst) { ok = 0; break; }
                wgpuCommandEncoderCopyBufferToBuffer(e,b,w[3],dst,w[4],w[5]);
            } else if (w[0] == 2) wgpuCommandEncoderClearBuffer(e,b,w[2],w[3]);
            else ok = 0;
        }
    }
    if (pass) { wgpuComputePassEncoderEnd(pass); wgpuComputePassEncoderRelease(pass); }
    if (timed && !started) ok = 0;
    if (timed && ok) {
        wgpuCommandEncoderResolveQuerySet(e,s->timer,0,2,s->resolve,0);
        wgpuCommandEncoderCopyBufferToBuffer(e,s->resolve,0,s->timestamps,0,16);
    }
    if (ok && !s->failed) {
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(e,NULL);
        wgpuQueueSubmit(s->queue,1,&cmd);
        wgpuCommandBufferRelease(cmd);
    }
    wgpuCommandEncoderRelease(e);
    if (timed && ok && !s->failed) {
        uint64_t ticks[2];
        if (!read_mapped(s,s->timestamps,ticks,16,false)) return 0;
        *ms = ticks[1] > ticks[0] ? (ticks[1]-ticks[0])*wgpuQueueGetTimestampPeriod(s->queue)/1e6 : 0;
    }
    return ok && !s->failed;
}
void yg_close(Stage *s) {
    if (!s) return;
    if (s->device) yg_wait(s);
    for (uint32_t i=1;i<s->bindings.capacity;i++) yg_release_bind(s,i);
    for (uint32_t i=1;i<s->pipelines.capacity;i++) {
        WGPUComputePipeline p = get(&s->pipelines,i);
        if (p) wgpuComputePipelineRelease(p);
    }
    for (uint32_t i=1;i<s->buffers.capacity;i++) yg_release_buffer(s,i);
    free(s->bindings.slots); free(s->pipelines.slots); free(s->buffers.slots);
    if (s->timer) wgpuQuerySetRelease(s->timer);
    if (s->resolve) wgpuBufferRelease(s->resolve);
    if (s->timestamps) wgpuBufferRelease(s->timestamps);
    if (s->queue) wgpuQueueRelease(s->queue);
    if (s->device) wgpuDeviceRelease(s->device);
    if (s->adapter) wgpuAdapterRelease(s->adapter);
    if (s->instance) wgpuInstanceRelease(s->instance);
    free(s);
}
