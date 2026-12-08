// Experimental CPU_REPACK routed experts, built against the pinned ggml in the M5 report.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Keep only the most recently used multi-row graph on each layer.
struct ExpertBatch {
    ggml_context *ops = nullptr;
    ggml_backend_buffer_t scratch = nullptr;
    ggml_tensor *input = nullptr, *ids = nullptr, *outputs = nullptr;
    ggml_cgraph *graph = nullptr;
    unsigned rows = 0;
    ~ExpertBatch() {
        if (scratch) ggml_backend_buffer_free(scratch);
        if (ops) ggml_free(ops);
    }
};
struct ExpertLayer {
    ggml_context *weights = nullptr, *ops = nullptr;
    ggml_backend_buffer_t packed = nullptr, scratch = nullptr;
    std::array<ggml_tensor *, 3> matrices{};
    ggml_tensor *input = nullptr, *ids = nullptr, *outputs = nullptr;
    ggml_cgraph *graph = nullptr;
    unsigned loaded = 0;
    std::unique_ptr<ExpertBatch> batch;
    ~ExpertLayer() {
        batch.reset();
        if (scratch)
            ggml_backend_buffer_free(scratch);
        if (packed)
            ggml_backend_buffer_free(packed);
        if (ops)
            ggml_free(ops);
        if (weights)
            ggml_free(weights);
    }
};
struct CpuExperts {
    ggml_backend_t cpu = nullptr;
    ggml_threadpool_t pool = nullptr;
    ggml_backend_buffer_type_t repack = nullptr;
    std::vector<std::unique_ptr<ExpertLayer>> layers;
    ~CpuExperts() {
        layers.clear();
        if (cpu)
            ggml_backend_free(cpu);
        if (pool)
            ggml_threadpool_free(pool);
    }
};
extern "C" void *expert_open(int threads) {
    if (threads < 1 || threads > 64)
        return nullptr;
    std::unique_ptr<CpuExperts> state(new (std::nothrow) CpuExperts);
    if (!state || !(state->cpu = ggml_backend_cpu_init()))
        return nullptr;
    auto params = ggml_threadpool_params_default(threads);
    params.poll = 0; // Workers sleep while the GPU runs other parts of the layer.
    state->pool = ggml_threadpool_new(&params);
    if (!state->pool)
        return nullptr;
    ggml_backend_cpu_set_threadpool(state->cpu, state->pool);
    ggml_backend_cpu_set_n_threads(state->cpu, threads);
    auto dev = ggml_backend_get_device(state->cpu);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto extras = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
    if (extras)
        for (auto types = extras(dev); types && *types; ++types) {
            if (strcmp(ggml_backend_buft_name(*types), "CPU_REPACK") == 0)
                state->repack = *types;
        }
    return state->repack ? state.release() : nullptr;
}
extern "C" int expert_layer(CpuExperts *s) {
    // This research backend supports the measured Qwen4-35B-A3B geometry.
    if (!s || s->layers.size() >= 40)
        return -1;
    auto layer = std::make_unique<ExpertLayer>();
    auto &l = *layer;
    l.weights = ggml_init({16384, nullptr, true});
    l.ops = ggml_init({1u << 20, nullptr, true});
    if (!l.weights || !l.ops)
        return -1;
    for (int i = 0; i < 3; ++i)
        l.matrices[i] = ggml_new_tensor_3d(l.weights, GGML_TYPE_Q4_K, i == 2 ? 512 : 2048,
                                           i == 2 ? 2048 : 512, 256);
    l.packed = ggml_backend_alloc_ctx_tensors_from_buft(l.weights, s->repack);
    if (!l.packed)
        return -1;
    ggml_backend_buffer_set_usage(l.packed, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    l.input = ggml_new_tensor_3d(l.ops, GGML_TYPE_F32, 2048, 1, 1);
    l.ids = ggml_new_tensor_2d(l.ops, GGML_TYPE_I32, 8, 1);
    auto gate = ggml_mul_mat_id(l.ops, l.matrices[0], l.input, l.ids);
    auto up = ggml_mul_mat_id(l.ops, l.matrices[1], l.input, l.ids);
    auto mid = ggml_swiglu_split(l.ops, gate, up);
    l.outputs = ggml_mul_mat_id(l.ops, l.matrices[2], mid, l.ids);
    l.graph = ggml_new_graph_custom(l.ops, 64, false);
    ggml_build_forward_expand(l.graph, l.outputs);
    l.scratch = ggml_backend_alloc_ctx_tensors(l.ops, s->cpu);
    if (!l.scratch)
        return -1;
    s->layers.push_back(std::move(layer));
    return static_cast<int>(s->layers.size() - 1);
}
extern "C" int expert_load(CpuExperts *s, unsigned layer, unsigned slot, const char *path,
                           uint64_t offset) {
    if (!s || layer >= s->layers.size() || slot >= 3 || !path)
        return -1;
    auto &l = *s->layers[layer];
    auto *tensor = l.matrices[slot];
    const size_t size = ggml_nbytes(tensor);
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return -1;
    struct stat info{};
    const auto page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const auto aligned = offset / page * page;
    const auto length = size + (offset - aligned);
    void *ptr = MAP_FAILED;
    if (!fstat(fd, &info) && S_ISREG(info.st_mode) &&
        offset <= static_cast<uint64_t>(info.st_size) &&
        size <= static_cast<uint64_t>(info.st_size) - offset)
        ptr = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, aligned);
    close(fd);
    if (ptr == MAP_FAILED)
        return -1;
    ggml_backend_tensor_set(tensor, static_cast<char *>(ptr) + (offset - aligned), 0, size);
    munmap(ptr, length);
    l.loaded |= 1u << slot;
    return 0;
}
extern "C" int expert_run(CpuExperts *s, unsigned layer, const float *x, const int32_t *ids,
                          const float *weights, float *result) {
    if (!s || layer >= s->layers.size() || !x || !ids || !weights || !result)
        return -1;
    auto &l = *s->layers[layer];
    if (l.loaded != 7)
        return -1;
    for (int i = 0; i < 8; ++i)
        if (ids[i] < 0 || ids[i] >= 256 || !std::isfinite(weights[i]))
            return -1;
    ggml_backend_tensor_set(l.input, x, 0, 2048 * sizeof(float));
    ggml_backend_tensor_set(l.ids, ids, 0, 8 * sizeof(int32_t));
    if (ggml_backend_graph_compute(s->cpu, l.graph) != GGML_STATUS_SUCCESS)
        return -1;
    const float *out = static_cast<const float *>(l.outputs->data);
    std::fill(result, result + 2048, 0.f);
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 2048; ++j)
            result[j] += weights[i] * out[i * 2048 + j];
    return 0;
}
extern "C" unsigned expert_max_batch() { return 32; }
extern "C" int expert_run_batch(CpuExperts *s, unsigned layer, unsigned rows,
                                const float *x, const int32_t *ids,
                                const float *weights, float *result) {
    if (!s || layer >= s->layers.size() || rows < 2 || rows > expert_max_batch() ||
        !x || !ids || !weights || !result) return -1;
    auto &l = *s->layers[layer];
    if (l.loaded != 7) return -1;
    for (unsigned j = 0; j < rows * 8; ++j)
        if (ids[j] < 0 || ids[j] >= 256 || !std::isfinite(weights[j])) return -1;
    if (!l.batch || l.batch->rows != rows) {
        auto b = std::make_unique<ExpertBatch>();
        b->rows = rows;
        b->ops = ggml_init({1u << 20, nullptr, true});
        if (!b->ops) return -1;
        b->input = ggml_new_tensor_3d(b->ops, GGML_TYPE_F32, 2048, 1, rows);
        b->ids = ggml_new_tensor_2d(b->ops, GGML_TYPE_I32, 8, rows);
        auto gate = ggml_mul_mat_id(b->ops, l.matrices[0], b->input, b->ids);
        auto up = ggml_mul_mat_id(b->ops, l.matrices[1], b->input, b->ids);
        auto mid = ggml_swiglu_split(b->ops, gate, up);
        b->outputs = ggml_mul_mat_id(b->ops, l.matrices[2], mid, b->ids);
        b->graph = ggml_new_graph_custom(b->ops, 64, false);
        ggml_build_forward_expand(b->graph, b->outputs);
        b->scratch = ggml_backend_alloc_ctx_tensors(b->ops, s->cpu);
        if (!b->scratch) return -1;
        l.batch = std::move(b);
    }
    auto &b = *l.batch;
    ggml_backend_tensor_set(b.input, x, 0, ggml_nbytes(b.input));
    ggml_backend_tensor_set(b.ids, ids, 0, ggml_nbytes(b.ids));
    if (ggml_backend_graph_compute(s->cpu, b.graph) != GGML_STATUS_SUCCESS) return -1;
    const auto *out = static_cast<const float *>(b.outputs->data);
    std::fill(result, result + rows * 2048, 0.f);
    for (unsigned t = 0; t < rows; ++t)
        for (unsigned e = 0; e < 8; ++e)
            for (unsigned j = 0; j < 2048; ++j)
                result[t * 2048 + j] += weights[t * 8 + e] * out[(t * 8 + e) * 2048 + j];
    return 0;
}
extern "C" void expert_close(CpuExperts *s) { delete s; }
