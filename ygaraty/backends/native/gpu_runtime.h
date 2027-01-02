#ifndef YGARATY_GPU_RUNTIME_H
#define YGARATY_GPU_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unified Native GPU Runtime ABI shared across Metal, Vulkan, and ROCm/HIP
 * for both inference (StageIR / ygaraty-agent) and resident Tape training. */

typedef enum {
    YG_BACKEND_METAL = 0,
    YG_BACKEND_VULKAN = 1,
    YG_BACKEND_HIP = 2,
} YGBackendKind;

enum {
    YG_BUF_STORAGE      = 1u << 0,
    YG_BUF_UNIFORM      = 1u << 1,
    YG_BUF_HOST_VISIBLE = 1u << 2,
    YG_BUF_DEVICE_LOCAL = 1u << 3,
};

typedef struct {
    uint32_t backend;
    char device_name[256];
    uint64_t max_buffer_bytes;
    uint64_t max_storage_binding_bytes;
    uint32_t max_storage_buffers_per_stage;
    uint32_t max_shared_memory_bytes;
    uint32_t max_workgroup_invocations;
    uint32_t supports_fp16;
    uint32_t supports_bf16;
} YGGpuDeviceInfo;

typedef struct YGGpuDevice YGGpuDevice;
typedef struct YGGpuBuffer YGGpuBuffer;

/* Device lifecycle & capability query. */
YGGpuDevice *yg_gpu_open(void);
void yg_gpu_close(YGGpuDevice *dev);
void yg_gpu_info(YGGpuDevice *dev, YGGpuDeviceInfo *out);

/* Buffer lifecycle & host/device transfers. */
YGGpuBuffer *yg_gpu_alloc(YGGpuDevice *dev, size_t bytes, uint32_t usage);
void yg_gpu_free(YGGpuDevice *dev, YGGpuBuffer *buf);
size_t yg_gpu_size(const YGGpuBuffer *buf);
void *yg_gpu_host_ptr(YGGpuBuffer *buf);
int yg_gpu_upload(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                  const void *src, size_t bytes);
int yg_gpu_download(YGGpuDevice *dev, YGGpuBuffer *buf, size_t offset,
                    void *dst, size_t bytes);
int yg_gpu_sync(YGGpuDevice *dev);

/* Backend native handle escape hatches for peak-speed GEMM / StageIR dispatch.
 * - Metal:  device = id<MTLDevice>, queue = id<MTLCommandQueue>, buffer = id<MTLBuffer>
 * - Vulkan: device = VkDevice*, queue = VkQueue*, buffer = VkBuffer*
 * - HIP:    device = int* (device_id), queue = hipStream_t, buffer = void* (device ptr)
 */
void *yg_gpu_native_device(YGGpuDevice *dev);
void *yg_gpu_native_queue(YGGpuDevice *dev);
void *yg_gpu_native_buffer(YGGpuBuffer *buf);

/* Canonical training command & descriptor ABI (shared by Metal, Vulkan, HIP). */
typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t offset;
    uint32_t stride;
} YGViewDesc;

typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t op;
    YGViewDesc a;
    YGViewDesc b;
    YGViewDesc c;
    YGViewDesc dest;
    float p0;
    float p1;
    float p2;
    float p3;
    float p4;
    float p5;
    uint32_t count;
    uint32_t ignore_index;
    uint32_t targets_offset;
    uint32_t aux_index;
} YGPointDims;

typedef struct {
    uint32_t n;
    uint32_t ci;
    uint32_t h;
    uint32_t w;
    uint32_t co;
    uint32_t k;
    uint32_t op;
    uint32_t total;
    uint32_t a_offset;
    uint32_t b_offset;
    uint32_t bias_offset;
    uint32_t out_offset;
} YGConvDims;

/* kind: 0 = point_f32/row_fast_f32, 1 = matmul_f32, 2 = matmul_f16/bf16, 3 = conv_f32 */
typedef struct {
    uint32_t kind;
    union {
        YGPointDims point;
        YGConvDims conv;
    } u;
} YGTrainOp;

/* Shared 256-thread fast-path threadgroup count across Metal, Vulkan, and HIP.
 * Returns 0 when the op should dispatch via the general point_f32 kernel. */
static inline uint32_t yg_train_fast_groups(const YGPointDims *p) {
    uint32_t op_code = p->op;
    if (op_code == 8u || op_code == 14u) {
        return 1u;
    }
    if (op_code == 15u || op_code == 20u || (op_code == 21u && p->aux_index == 0u)) {
        return p->m;
    }
    if (op_code == 21u && p->aux_index == 1u) {
        return (p->n + 255u) / 256u;
    }
    if ((op_code == 25u || op_code == 26u) &&
        p->count > 0u &&
        (p->aux_index & 0xFFFFu) > 0u && (p->aux_index & 0xFFFFu) <= 128u &&
        (op_code == 25u || p->k > 0u)) {
        uint32_t T = p->count;
        uint32_t Dh = p->aux_index & 0xFFFFu;
        uint32_t pass_id = p->aux_index >> 16u;
        uint32_t D = (op_code == 25u) ? p->n : p->b.cols;
        uint32_t D_kv = (p->a.cols - D) / 2u;
        uint32_t H_groups = (op_code == 26u && pass_id == 1u) ? (D_kv / Dh) : (D / Dh);
        uint32_t tiles = (T + 63u) / 64u;
        return (p->m / T) * H_groups * tiles;
    }
    if ((op_code == 28u || op_code == 29u || op_code == 30u) &&
        p->count > 0u &&
        p->ignore_index > 0u &&
        (p->aux_index & 0xFFFFu) > 0u && (p->aux_index & 0xFFFFu) <= 128u &&
        (op_code != 30u || p->k > 0u)) {
        uint32_t Tq = p->count;
        uint32_t Tkv = p->ignore_index;
        uint32_t Dh = p->aux_index & 0xFFFFu;
        uint32_t pass_id = p->aux_index >> 16u;
        uint32_t D = (op_code == 30u) ? p->a.cols : p->n;
        uint32_t D_kv = p->b.cols / 2u;
        uint32_t B = (op_code == 30u) ? (p->m / Tkv) : (p->m / Tq);
        uint32_t H_groups = (op_code == 30u && pass_id == 1u) ? (D_kv / Dh) : (D / Dh);
        uint32_t tiles = (op_code == 30u && pass_id == 1u) ? ((Tkv + 63u) / 64u) : ((Tq + 63u) / 64u);
        return B * H_groups * tiles;
    }
    return 0u;
}

/* Unified native training executor C ABI (implemented on top of yg_gpu_*). */
void *yg_train_ctx_create(const char *shader_path);
void yg_train_ctx_destroy(void *raw_ctx);
const char *yg_train_device_name(void *raw_ctx);
YGGpuDevice *yg_train_gpu_device(void *raw_ctx);
int yg_train_device_info(void *raw_ctx, YGGpuDeviceInfo *out);
float *yg_train_ensure_arena(void *raw_ctx, size_t num_floats);
uint32_t *yg_train_ensure_targets(void *raw_ctx, size_t num_u32);
int yg_train_upload_arena(void *raw_ctx, size_t offset, size_t count);
int yg_train_download_arena(void *raw_ctx, size_t offset, size_t count);
int yg_train_execute_ops(void *raw_ctx, const YGTrainOp *ops, uint32_t num_ops);

#ifdef __cplusplus
}
#endif

#endif /* YGARATY_GPU_RUNTIME_H */
