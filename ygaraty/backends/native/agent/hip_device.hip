// Direct ROCm/HIP implementation of stage_commands.h built on the shared yg_gpu_* ABI.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "../gpu_runtime.h"
#include "../stage_commands.h"
}

namespace {
struct HipPipe {
    hipModule_t module{};
    hipFunction_t fn{};
    uint32_t block_x{64}, block_y{1}, block_z{1};
    uint32_t shared_bytes{0};
};
struct HipBinding {
    uint32_t pipeline{};
    std::vector<uint32_t> buf_ids;
    std::vector<uint32_t> offsets;
};
} // namespace

struct Stage {
    YGGpuDevice *gpu{};
    YGGpuDeviceInfo info{};
    std::vector<YGGpuBuffer *> buffers{1, nullptr};
    std::vector<uint32_t> free_buffers;
    std::vector<HipPipe> pipes{1};
    std::vector<HipBinding> bindings{1};
};

extern "C" Stage *yg_open(void) {
    YGGpuDevice *gpu = yg_gpu_open();
    if (!gpu) return nullptr;
    auto *s = new Stage;
    s->gpu = gpu;
    yg_gpu_info(gpu, &s->info);
    return s;
}

extern "C" void yg_close(Stage *s) {
    if (!s) return;
    yg_gpu_sync(s->gpu);
    for (size_t i = 1; i < s->buffers.size(); ++i) {
        if (s->buffers[i]) yg_gpu_free(s->gpu, s->buffers[i]);
    }
    for (size_t i = 1; i < s->pipes.size(); ++i) {
        if (s->pipes[i].module) hipModuleUnload(s->pipes[i].module);
    }
    yg_gpu_close(s->gpu);
    delete s;
}

extern "C" void yg_name(Stage *s, char out[256]) {
    if (!s) { out[0] = '\0'; return; }
    std::snprintf(out, 256, "%s", s->info.device_name);
}

extern "C" void yg_limits(Stage *s, uint64_t out[6]) {
    if (!s) return;
    out[0] = s->info.max_buffer_bytes;
    out[1] = s->info.max_storage_binding_bytes;
    out[2] = s->info.max_storage_buffers_per_stage;
    out[3] = s->info.max_shared_memory_bytes;
    out[4] = s->info.max_workgroup_invocations;
    out[5] = 0;
}

extern "C" uint32_t yg_buffer(Stage *s, uint32_t size, uint32_t usage) {
    if (!s) return 0;
    uint32_t flags = YG_BUF_STORAGE | YG_BUF_HOST_VISIBLE;
    if (usage & 64u) flags |= YG_BUF_UNIFORM;
    YGGpuBuffer *b = yg_gpu_alloc(s->gpu, size, flags);
    if (!b) return 0;
    if (!s->free_buffers.empty()) {
        uint32_t id = s->free_buffers.back();
        s->free_buffers.pop_back();
        s->buffers[id] = b;
        return id;
    }
    s->buffers.push_back(b);
    return static_cast<uint32_t>(s->buffers.size() - 1);
}

extern "C" void yg_release_buffer(Stage *s, uint32_t id) {
    if (!s || id == 0 || id >= s->buffers.size() || !s->buffers[id]) return;
    yg_gpu_free(s->gpu, s->buffers[id]);
    s->buffers[id] = nullptr;
    s->free_buffers.push_back(id);
}

extern "C" int yg_write(Stage *s, uint32_t id, uint32_t offset, const void *data, uint32_t bytes) {
    if (!s || id == 0 || id >= s->buffers.size() || !s->buffers[id]) return 0;
    return yg_gpu_upload(s->gpu, s->buffers[id], offset, data, bytes) == 0 ? 1 : 0;
}

extern "C" uint32_t yg_hip_pipeline(Stage *s, const void *hsaco_bytes, const char *entry,
                                    const uint32_t threads[3], uint32_t shared_bytes) {
    if (!s || !hsaco_bytes || !entry) return 0;
    HipPipe p{};
    if (hipModuleLoadData(&p.module, hsaco_bytes) != hipSuccess) return 0;
    if (hipModuleGetFunction(&p.fn, p.module, entry) != hipSuccess) {
        hipModuleUnload(p.module);
        return 0;
    }
    if (threads) {
        p.block_x = threads[0] ? threads[0] : 64u;
        p.block_y = threads[1] ? threads[1] : 1u;
        p.block_z = threads[2] ? threads[2] : 1u;
    }
    p.shared_bytes = shared_bytes;
    s->pipes.push_back(p);
    return static_cast<uint32_t>(s->pipes.size() - 1);
}

extern "C" uint32_t yg_bind(Stage *s, uint32_t pipeline, const uint32_t *triples, uint32_t count) {
    if (!s || pipeline == 0 || pipeline >= s->pipes.size()) return 0;
    HipBinding b{};
    b.pipeline = pipeline;
    b.buf_ids.reserve(count);
    b.offsets.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        b.buf_ids.push_back(triples[i * 3 + 0]);
        b.offsets.push_back(triples[i * 3 + 1]);
    }
    s->bindings.push_back(std::move(b));
    return static_cast<uint32_t>(s->bindings.size() - 1);
}

extern "C" int yg_wait(Stage *s) {
    if (!s) return 0;
    return yg_gpu_sync(s->gpu) == 0 ? 1 : 0;
}

extern "C" int yg_map(Stage *s, uint32_t id, void *out, uint32_t bytes) {
    if (!s || id == 0 || id >= s->buffers.size() || !s->buffers[id]) return 0;
    return yg_gpu_download(s->gpu, s->buffers[id], 0, out, bytes) == 0 ? 1 : 0;
}

extern "C" int yg_execute(Stage *s, const uint32_t *commands, uint32_t count, int timed, double *ms) {
    if (!s) return 0;
    hipStream_t stream = reinterpret_cast<hipStream_t>(yg_gpu_native_queue(s->gpu));
    hipEvent_t t0{}, t1{};
    if (timed) {
        hipEventCreate(&t0);
        hipEventCreate(&t1);
        hipEventRecord(t0, stream);
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t *c = commands + i * 6;
        if (c[0] == YG_CMD_DISPATCH) {
            uint32_t bid = c[1];
            if (bid == 0 || bid >= s->bindings.size()) return 0;
            const auto &b = s->bindings[bid];
            const auto &p = s->pipes[b.pipeline];
            std::vector<void *> ptrs(b.buf_ids.size());
            std::vector<void *> args(b.buf_ids.size());
            for (size_t k = 0; k < b.buf_ids.size(); ++k) {
                uint32_t id = b.buf_ids[k];
                if (id == 0 || id >= s->buffers.size() || !s->buffers[id]) return 0;
                uint8_t *base = reinterpret_cast<uint8_t *>(yg_gpu_native_buffer(s->buffers[id]));
                ptrs[k] = base + b.offsets[k];
                args[k] = &ptrs[k];
            }
            if (hipModuleLaunchKernel(p.fn, c[2], c[3], c[4], p.block_x, p.block_y, p.block_z,
                                      p.shared_bytes, stream, args.data(), nullptr) != hipSuccess) {
                return 0;
            }
        } else if (c[0] == YG_CMD_COPY) {
            uint32_t src_id = c[1], dst_id = c[2], src_off = c[3], dst_off = c[4], bytes = c[5];
            if (!src_id || src_id >= s->buffers.size() || !dst_id || dst_id >= s->buffers.size()) return 0;
            uint8_t *src = reinterpret_cast<uint8_t *>(yg_gpu_native_buffer(s->buffers[src_id])) + src_off;
            uint8_t *dst = reinterpret_cast<uint8_t *>(yg_gpu_native_buffer(s->buffers[dst_id])) + dst_off;
            if (hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream) != hipSuccess) return 0;
        } else if (c[0] == YG_CMD_FILL_ZERO) {
            uint32_t id = c[1], off = c[2], bytes = c[3];
            if (!id || id >= s->buffers.size() || !s->buffers[id]) return 0;
            uint8_t *dst = reinterpret_cast<uint8_t *>(yg_gpu_native_buffer(s->buffers[id])) + off;
            if (hipMemsetAsync(dst, 0, bytes, stream) != hipSuccess) return 0;
        }
    }
    if (timed) {
        hipEventRecord(t1, stream);
        hipEventSynchronize(t1);
        float elapsed_ms = 0.0f;
        hipEventElapsedTime(&elapsed_ms, t0, t1);
        if (ms) *ms = static_cast<double>(elapsed_ms);
        hipEventDestroy(t0);
        hipEventDestroy(t1);
    } else if (yg_gpu_sync(s->gpu) != 0) {
        return 0;
    }
    return 1;
}

extern "C" int yg_execute_profiled(Stage *s, const uint32_t *commands, uint32_t count,
                                   double *out_ms, uint32_t max_dispatches, uint32_t *out_dispatches) {
    double total_ms = 0.0;
    int ok = yg_execute(s, commands, count, 1, &total_ms);
    if (out_dispatches) *out_dispatches = (ok && max_dispatches > 0) ? 1u : 0u;
    if (ok && out_ms && max_dispatches > 0) out_ms[0] = total_ms;
    return ok;
}
