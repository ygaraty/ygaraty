// Native AMD ROCm/HIP GPU training backend for Ygaraty (MI300X / MI250X / ROCm).
// Implements the exact same yg_train_* C ABI as metal_training.m & vulkan_training.c,
// using rocBLAS FP16-compute/FP32-accum Matrix Cores + HBM3-resident arena execution.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t offset;
    uint32_t stride;
} YGView;

typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t op;
    YGView a;
    YGView b;
    YGView c;
    YGView dest;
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

typedef struct {
    uint32_t kind; // 0=point, 1=matmul_f32, 2=matmul_f16, 3=conv
    union {
        YGPointDims point;
        YGConvDims conv;
    } u;
} YGTrainOp;

__device__ __forceinline__ uint32_t at_view(YGView v, uint32_t r, uint32_t col) {
    uint32_t rr = (v.rows == 1u) ? 0u : r;
    uint32_t cc = (v.cols == 1u) ? 0u : col;
    return v.offset + rr * v.stride + cc;
}

__device__ __forceinline__ void store_checked(
    float *arena, YGView dest, uint32_t r, uint32_t col, float val, uint32_t *fault
) {
    if (!isfinite(val)) {
        atomicExch(fault, 1u);
    }
    arena[dest.offset + r * dest.stride + col] = val;
}

__global__ void cast_f32_to_bf16(const float *src, rocblas_bfloat16 *dst, uint32_t src_off, uint32_t dst_off, uint32_t count) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < count) {
        dst[dst_off + gid] = rocblas_bfloat16(src[src_off + gid]);
    }
}

__global__ void emb_bwd_scatter_f32(float *arena, YGPointDims d, const uint32_t *targets) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = d.a.rows * d.a.cols;
    if (gid >= total) return;
    uint32_t r = gid / d.a.cols;
    uint32_t col = gid % d.a.cols;
    uint32_t tok = targets[d.targets_offset + r];
    if (tok < d.dest.rows) {
        atomicAdd(&arena[d.dest.offset + tok * d.dest.stride + col], arena[at_view(d.a, r, col)]);
    }
}

__global__ void sum_sq_multi_f32(float *arena, YGPointDims d, uint32_t *fault) {
    __shared__ float s0[256];
    uint32_t tid = threadIdx.x;
    uint32_t total = d.a.rows * d.a.cols;
    uint32_t cols = d.a.cols;
    uint32_t stride = gridDim.x * 256u;
    float acc = 0.0f;
    for (uint32_t idx = blockIdx.x * 256u + tid; idx < total; idx += stride) {
        float x = arena[at_view(d.a, idx / cols, idx % cols)];
        acc += x * x;
    }
    s0[tid] = acc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s0[tid] += s0[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        if (!isfinite(s0[0])) atomicExch(fault, 1u);
        atomicAdd(&arena[d.dest.offset], s0[0]);
    }
}

__global__ void ln_bwd_dgamma_multi_f32(float *arena, YGPointDims d, uint32_t *fault) {
    __shared__ float s0[256];
    uint32_t tid = threadIdx.x;
    uint32_t cols = d.a.cols;
    uint32_t col = blockIdx.y * 256u + tid;
    float acc = 0.0f;
    for (uint32_t r = blockIdx.x; r < d.a.rows; r += gridDim.x) {
        float sum = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) sum += arena[at_view(d.a, r, j)];
        s0[tid] = sum;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        float mean = s0[0] / float(cols);
        __syncthreads();
        float vsum = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) {
            float diff = arena[at_view(d.a, r, j)] - mean;
            vsum += diff * diff;
        }
        s0[tid] = vsum;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        float inv = rsqrtf(s0[0] / float(cols) + d.p3);
        __syncthreads();
        if (col < cols) {
            float norm = (arena[at_view(d.a, r, col)] - mean) * inv;
            acc += arena[at_view(d.c, r, col)] * norm;
        }
    }
    if (col < cols) {
        if (!isfinite(acc)) atomicExch(fault, 1u);
        atomicAdd(&arena[d.dest.offset + col], acc);
    }
}

__global__ void ln_bwd_dbeta_multi_f32(float *arena, YGPointDims d, uint32_t *fault) {
    uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= d.c.cols) return;
    float acc = 0.0f;
    for (uint32_t r = blockIdx.x; r < d.c.rows; r += gridDim.x) {
        acc += arena[at_view(d.c, r, col)];
    }
    if (!isfinite(acc)) atomicExch(fault, 1u);
    atomicAdd(&arena[d.dest.offset + col], acc);
}

__global__ void ce_fwd_row_f32(float *arena, YGPointDims d, uint32_t *fault, const uint32_t *targets) {
    __shared__ float s0[256];
    __shared__ float s1[256];
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t cols = d.a.cols;
    uint32_t t = targets[d.targets_offset + r];
    if (t == d.ignore_index) return;
    float hi = -INFINITY;
    for (uint32_t j = tid; j < cols; j += 256u) {
        float x = arena[at_view(d.a, r, j)];
        if (x > hi) hi = x;
    }
    s0[tid] = hi;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off && s0[tid + off] > s0[tid]) s0[tid] = s0[tid + off];
        __syncthreads();
    }
    float highest = s0[0];
    __syncthreads();
    float se = 0.0f, sx = 0.0f;
    for (uint32_t j = tid; j < cols; j += 256u) {
        float x = arena[at_view(d.a, r, j)] - highest;
        se += expf(x);
        sx += x;
    }
    s0[tid] = se;
    s1[tid] = sx;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            s0[tid] += s0[tid + off];
            s1[tid] += s1[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float logtotal = logf(s0[0]);
        float target_loss = logtotal - (arena[at_view(d.a, r, t)] - highest);
        float smooth_loss = logtotal - s1[0] / float(cols);
        float row_loss = ((1.0f - d.p0) * target_loss + d.p0 * smooth_loss) / float(d.count);
        if (!isfinite(row_loss)) atomicExch(fault, 1u);
        atomicAdd(&arena[d.dest.offset], row_loss);
    }
}

__global__ void matmul_fallback_f32(float *arena, YGPointDims d, uint32_t *fault) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= d.m || col >= d.n) return;
    float acc = 0.0f;
    for (uint32_t kk = 0u; kk < d.k; kk++) {
        acc += arena[at_view(d.a, row, kk)] * arena[at_view(d.b, kk, col)];
    }
    store_checked(arena, d.dest, row, col, acc, fault);
}

__global__ void point_f32(float *arena, YGPointDims d, uint32_t *fault, const uint32_t *targets) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = d.m * d.n;
    if (gid >= total) return;
    uint32_t row = gid / d.n;
    uint32_t col = gid % d.n;
    float value = 0.0f;
    uint32_t op = d.op;

    if (op == 6u) {
        value = arena[at_view(d.a, col, row)];
    } else if (op == 7u || op == 8u) {
        for (uint32_t r = 0u; r < d.a.rows; r++) {
            for (uint32_t j = 0u; j < d.a.cols; j++) {
                float x = arena[at_view(d.a, r, j)];
                value += (op == 8u) ? (x * x) : x;
            }
        }
    } else if (op == 9u) {
        for (uint32_t r = 0u; r < d.a.rows; r++) {
            value += arena[at_view(d.a, r, col)];
        }
    } else if (op == 14u || op == 15u) {
        uint32_t first = (op == 15u) ? row : 0u;
        uint32_t last = (op == 15u) ? (row + 1u) : d.a.rows;
        for (uint32_t r = first; r < last; r++) {
            uint32_t t = targets[d.targets_offset + r];
            if (t == d.ignore_index) continue;
            float highest = arena[at_view(d.a, r, 0u)];
            for (uint32_t j = 1u; j < d.a.cols; j++) {
                float x = arena[at_view(d.a, r, j)];
                if (x > highest) highest = x;
            }
            float sum_exp = 0.0f;
            float sum_x = 0.0f;
            for (uint32_t j = 0u; j < d.a.cols; j++) {
                float x = arena[at_view(d.a, r, j)] - highest;
                sum_exp += expf(x);
                sum_x += x;
            }
            if (op == 14u) {
                float logtotal = logf(sum_exp);
                float target_loss = logtotal - (arena[at_view(d.a, r, t)] - highest);
                float smooth_loss = logtotal - sum_x / float(d.a.cols);
                value += (1.0f - d.p0) * target_loss + d.p0 * smooth_loss;
            } else {
                float prob = expf(arena[at_view(d.a, r, col)] - highest) / sum_exp;
                float g = prob - d.p0 / float(d.a.cols);
                if (col == t) g -= (1.0f - d.p0);
                value = g * arena[at_view(d.b, 0u, 0u)];
            }
        }
        value /= float(d.count);
    } else if (op == 18u) {
        float highest = -INFINITY;
        for (uint32_t j = 0u; j < d.a.cols; j++) {
            float x = arena[at_view(d.a, row, j)];
            if (x > highest) highest = x;
        }
        float sum_exp = 0.0f;
        for (uint32_t j = 0u; j < d.a.cols; j++) {
            sum_exp += expf(arena[at_view(d.a, row, j)] - highest);
        }
        value = expf(arena[at_view(d.a, row, col)] - highest) / sum_exp;
    } else if (op == 19u) {
        float dot = 0.0f;
        for (uint32_t j = 0u; j < d.a.cols; j++) {
            dot += arena[at_view(d.a, row, j)] * arena[at_view(d.b, row, j)];
        }
        value = arena[at_view(d.a, row, col)] * (arena[at_view(d.b, row, col)] - dot);
    } else if (op == 20u) {
        float mean = 0.0f;
        for (uint32_t j = 0u; j < d.a.cols; j++) mean += arena[at_view(d.a, row, j)];
        mean /= float(d.a.cols);
        float var = 0.0f;
        for (uint32_t j = 0u; j < d.a.cols; j++) {
            float diff = arena[at_view(d.a, row, j)] - mean;
            var += diff * diff;
        }
        float inv = rsqrtf(var / float(d.a.cols) + d.p3);
        float norm = (arena[at_view(d.a, row, col)] - mean) * inv;
        value = norm * arena[at_view(d.b, 0u, col)] + arena[at_view(d.c, 0u, col)];
    } else if (op == 21u) {
        if (d.aux_index == 2u) {
            for (uint32_t r = 0u; r < d.c.rows; r++) value += arena[at_view(d.c, r, col)];
        } else if (d.aux_index == 1u) {
            for (uint32_t r = 0u; r < d.a.rows; r++) {
                float mean = 0.0f;
                for (uint32_t j = 0u; j < d.a.cols; j++) mean += arena[at_view(d.a, r, j)];
                mean /= float(d.a.cols);
                float var = 0.0f;
                for (uint32_t j = 0u; j < d.a.cols; j++) {
                    float diff = arena[at_view(d.a, r, j)] - mean;
                    var += diff * diff;
                }
                float inv = rsqrtf(var / float(d.a.cols) + d.p3);
                float norm = (arena[at_view(d.a, r, col)] - mean) * inv;
                value += arena[at_view(d.c, r, col)] * norm;
            }
        } else {
            float mean = 0.0f;
            for (uint32_t j = 0u; j < d.a.cols; j++) mean += arena[at_view(d.a, row, j)];
            mean /= float(d.a.cols);
            float var = 0.0f;
            for (uint32_t j = 0u; j < d.a.cols; j++) {
                float diff = arena[at_view(d.a, row, j)] - mean;
                var += diff * diff;
            }
            float inv = rsqrtf(var / float(d.a.cols) + d.p3);
            float g_mean = 0.0f;
            float g_norm_mean = 0.0f;
            for (uint32_t j = 0u; j < d.a.cols; j++) {
                float norm_j = (arena[at_view(d.a, row, j)] - mean) * inv;
                float g_j = arena[at_view(d.c, row, j)] * arena[at_view(d.b, 0u, j)];
                g_mean += g_j;
                g_norm_mean += g_j * norm_j;
            }
            g_mean /= float(d.a.cols);
            g_norm_mean /= float(d.a.cols);
            float norm_c = (arena[at_view(d.a, row, col)] - mean) * inv;
            float g_c = arena[at_view(d.c, row, col)] * arena[at_view(d.b, 0u, col)];
            value = inv * (g_c - g_mean - norm_c * g_norm_mean);
        }
    } else if (op == 22u) {
        uint32_t tok = targets[d.targets_offset + row];
        value = arena[at_view(d.a, tok, col)];
    } else if (op == 23u) {
        for (uint32_t r = 0u; r < d.a.rows; r++) {
            if (targets[d.targets_offset + r] == row) {
                value += arena[at_view(d.a, r, col)];
            }
        }
    } else if (op == 24u) {
        uint32_t seq_len = d.a.cols;
        uint32_t q_pos = row % seq_len;
        value = (col > q_pos) ? -1e9f : arena[at_view(d.a, row, col)];
    } else {
        float x = arena[at_view(d.a, row, col)];
        if (op == 0u) value = x;
        else if (op == 1u) value = x + arena[at_view(d.b, row, col)];
        else if (op == 2u) value = x * arena[at_view(d.b, row, col)];
        else if (op == 3u) value = x * d.p0;
        else if (op == 4u) value = (x > 0.0f) ? x : 0.0f;
        else if (op == 5u) value = (x > 0.0f) ? arena[at_view(d.b, row, col)] : 0.0f;
        else if (op == 10u) value = 1.0f / (sqrtf(x) + d.p3);
        else if (op == 11u) value = d.p1 * x + (1.0f - d.p1) * arena[at_view(d.b, row, col)];
        else if (op == 12u) {
            float y = arena[at_view(d.b, row, col)];
            value = d.p2 * x + (1.0f - d.p2) * y * y;
        } else if (op == 13u) {
            float mean = arena[at_view(d.b, row, col)] / d.p4;
            float variance = arena[at_view(d.c, row, col)] / d.p5;
            float w_dec = (d.p1 > 0.0f) ? (x * (1.0f - d.p0 * d.p1)) : x;
            value = w_dec - (d.p0 * mean) / (sqrtf(variance) + d.p3);
        } else if (op == 16u) {
            float norm = sqrtf(arena[at_view(d.b, 0u, 0u)]);
            float factor = (norm > d.p0) ? (d.p0 / norm) : 1.0f;
            value = x * factor;
        } else if (op == 17u) {
            value = x - d.p0 * arena[at_view(d.b, row, col)];
        } else if (op == 27u) {
            if (d.p0 <= 0.0f) {
                value = x;
            } else {
                uint32_t h = gid ^ (d.aux_index * 2654435761u) ^ (d.count * 2246822519u);
                h ^= h >> 16u;
                h *= 0x7feb352du;
                h ^= h >> 15u;
                h *= 0x846ca68bu;
                h ^= h >> 16u;
                float u = float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
                value = (u >= d.p0) ? (x / (1.0f - d.p0)) : 0.0f;
            }
        }
    }
    store_checked(arena, d.dest, row, col, value, fault);
}

__device__ __forceinline__ uint32_t conv_xi(YGConvDims d, uint32_t n, uint32_t c, uint32_t y, uint32_t x) {
    return d.a_offset + ((n * d.ci + c) * d.h + y) * d.w + x;
}
__device__ __forceinline__ uint32_t conv_yi(YGConvDims d, uint32_t base, uint32_t n, uint32_t c, uint32_t y, uint32_t x) {
    return base + ((n * d.co + c) * d.h + y) * d.w + x;
}
__device__ __forceinline__ uint32_t conv_wi(YGConvDims d, uint32_t o, uint32_t c, uint32_t y, uint32_t x) {
    return d.b_offset + ((o * d.ci + c) * d.k + y) * d.k + x;
}

__global__ void conv_f32(float *arena, YGConvDims d, uint32_t *fault) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.total) return;
    int p = int(d.k / 2u);
    float sum = 0.0f;

    if (d.op == 0u) {
        uint32_t x = i % d.w;
        uint32_t y = (i / d.w) % d.h;
        uint32_t o = (i / (d.w * d.h)) % d.co;
        uint32_t n = i / (d.w * d.h * d.co);
        sum = arena[d.bias_offset + o];
        for (uint32_t c = 0u; c < d.ci; c++) {
            for (uint32_t ky = 0u; ky < d.k; ky++) {
                for (uint32_t kx = 0u; kx < d.k; kx++) {
                    int yy = int(y) + int(ky) - p;
                    int xx = int(x) + int(kx) - p;
                    if (yy >= 0 && yy < int(d.h) && xx >= 0 && xx < int(d.w)) {
                        sum += arena[conv_xi(d, n, c, uint32_t(yy), uint32_t(xx))] * arena[conv_wi(d, o, c, ky, kx)];
                    }
                }
            }
        }
    } else if (d.op == 1u) {
        uint32_t x = i % d.w;
        uint32_t y = (i / d.w) % d.h;
        uint32_t c = (i / (d.w * d.h)) % d.ci;
        uint32_t n = i / (d.w * d.h * d.ci);
        for (uint32_t o = 0u; o < d.co; o++) {
            for (uint32_t ky = 0u; ky < d.k; ky++) {
                for (uint32_t kx = 0u; kx < d.k; kx++) {
                    int yy = int(y) + p - int(ky);
                    int xx = int(x) + p - int(kx);
                    if (yy >= 0 && yy < int(d.h) && xx >= 0 && xx < int(d.w)) {
                        sum += arena[conv_yi(d, d.a_offset, n, o, uint32_t(yy), uint32_t(xx))] * arena[conv_wi(d, o, c, ky, kx)];
                    }
                }
            }
        }
    } else if (d.op == 2u) {
        uint32_t kx = i % d.k;
        uint32_t ky = (i / d.k) % d.k;
        uint32_t c = (i / (d.k * d.k)) % d.ci;
        uint32_t o = i / (d.k * d.k * d.ci);
        for (uint32_t n = 0u; n < d.n; n++) {
            for (uint32_t y = 0u; y < d.h; y++) {
                for (uint32_t x = 0u; x < d.w; x++) {
                    int yy = int(y) + int(ky) - p;
                    int xx = int(x) + int(kx) - p;
                    if (yy >= 0 && yy < int(d.h) && xx >= 0 && xx < int(d.w)) {
                        sum += arena[conv_xi(d, n, c, uint32_t(yy), uint32_t(xx))] * arena[conv_yi(d, d.b_offset, n, o, y, x)];
                    }
                }
            }
        }
    } else if (d.op == 3u) {
        for (uint32_t n = 0u; n < d.n; n++) {
            for (uint32_t y = 0u; y < d.h; y++) {
                for (uint32_t x = 0u; x < d.w; x++) {
                    sum += arena[conv_yi(d, d.a_offset, n, i, y, x)];
                }
            }
        }
    } else if (d.op == 4u || d.op == 5u) {
        uint32_t width = (d.op == 4u) ? (d.w / 2u) : d.w;
        uint32_t height = (d.op == 4u) ? (d.h / 2u) : d.h;
        uint32_t x = i % width;
        uint32_t y = (i / width) % height;
        uint32_t c = (i / (width * height)) % d.ci;
        uint32_t n = i / (width * height * d.ci);
        uint32_t px = (d.op == 4u) ? x : (x / 2u);
        uint32_t py = (d.op == 4u) ? y : (y / 2u);
        uint32_t winner = ((n * d.ci + c) * d.h + py * 2u) * d.w + px * 2u;
        float best = arena[d.a_offset + winner];
        for (uint32_t t = 1u; t < 4u; t++) {
            uint32_t at = ((n * d.ci + c) * d.h + py * 2u + t / 2u) * d.w + px * 2u + (t % 2u);
            if (arena[d.a_offset + at] > best) {
                best = arena[d.a_offset + at];
                winner = at;
            }
        }
        if (d.op == 4u) {
            sum = best;
        } else if (i == winner) {
            sum = arena[d.b_offset + ((n * d.ci + c) * (d.h / 2u) + py) * (d.w / 2u) + px];
        }
    } else if (d.op == 6u) {
        uint32_t n = i / d.ci;
        uint32_t c = i % d.ci;
        for (uint32_t y = 0u; y < d.h; y++) {
            for (uint32_t x = 0u; x < d.w; x++) {
                sum += arena[conv_xi(d, n, c, y, x)];
            }
        }
        sum /= float(d.h * d.w);
    } else {
        sum = arena[d.a_offset + i / (d.h * d.w)] / float(d.h * d.w);
    }
    if (!isfinite(sum)) {
        atomicExch(fault, 1u);
    }
    arena[d.out_offset + i] = sum;
}

__global__ void row_fast_f32(float *arena, YGPointDims d, uint32_t *fault, const uint32_t *targets) {
    __shared__ float s0[256];
    __shared__ float s1[256];
    __shared__ float s_lse[2048];
    __shared__ float s_d[2048];
    uint32_t tg_id = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t op = d.op;

    if (op == 8u) {
        uint32_t total = d.a.rows * d.a.cols;
        uint32_t cols = d.a.cols;
        float acc = 0.0f;
        for (uint32_t idx = tid; idx < total; idx += 256u) {
            float x = arena[at_view(d.a, idx / cols, idx % cols)];
            acc += x * x;
        }
        s0[tid] = acc;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        if (tid == 0u) store_checked(arena, d.dest, 0u, 0u, s0[0], fault);
    } else if (op == 14u) {
        float total_loss = 0.0f;
        uint32_t cols = d.a.cols;
        for (uint32_t r = 0u; r < d.a.rows; r++) {
            uint32_t t = targets[d.targets_offset + r];
            if (t == d.ignore_index) continue;
            float hi = -INFINITY;
            for (uint32_t j = tid; j < cols; j += 256u) {
                float x = arena[at_view(d.a, r, j)];
                if (x > hi) hi = x;
            }
            s0[tid] = hi;
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tid < off && s0[tid + off] > s0[tid]) s0[tid] = s0[tid + off];
                __syncthreads();
            }
            float highest = s0[0];
            __syncthreads();
            float se = 0.0f;
            float sx = 0.0f;
            for (uint32_t j = tid; j < cols; j += 256u) {
                float x = arena[at_view(d.a, r, j)] - highest;
                se += expf(x);
                sx += x;
            }
            s0[tid] = se;
            s1[tid] = sx;
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tid < off) {
                    s0[tid] += s0[tid + off];
                    s1[tid] += s1[tid + off];
                }
                __syncthreads();
            }
            if (tid == 0u) {
                float logtotal = logf(s0[0]);
                float target_loss = logtotal - (arena[at_view(d.a, r, t)] - highest);
                float smooth_loss = logtotal - s1[0] / float(cols);
                total_loss += (1.0f - d.p0) * target_loss + d.p0 * smooth_loss;
            }
            __syncthreads();
        }
        if (tid == 0u) store_checked(arena, d.dest, 0u, 0u, total_loss / float(d.count), fault);
    } else if (op == 15u) {
        uint32_t r = tg_id;
        uint32_t cols = d.a.cols;
        uint32_t t = targets[d.targets_offset + r];
        if (t == d.ignore_index) {
            for (uint32_t j = tid; j < cols; j += 256u) store_checked(arena, d.dest, r, j, 0.0f, fault);
            return;
        }
        float hi = -INFINITY;
        for (uint32_t j = tid; j < cols; j += 256u) {
            float x = arena[at_view(d.a, r, j)];
            if (x > hi) hi = x;
        }
        s0[tid] = hi;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off && s0[tid + off] > s0[tid]) s0[tid] = s0[tid + off];
            __syncthreads();
        }
        float highest = s0[0];
        __syncthreads();
        float se = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) se += expf(arena[at_view(d.a, r, j)] - highest);
        s0[tid] = se;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        float inv_se = 1.0f / s0[0];
        float seed_div = arena[at_view(d.b, 0u, 0u)] / float(d.count);
        float smooth_term = d.p0 / float(cols);
        for (uint32_t j = tid; j < cols; j += 256u) {
            float prob = expf(arena[at_view(d.a, r, j)] - highest) * inv_se;
            float g = prob - smooth_term;
            if (j == t) g -= (1.0f - d.p0);
            store_checked(arena, d.dest, r, j, g * seed_div, fault);
        }
    } else if (op == 20u) {
        uint32_t r = tg_id;
        uint32_t cols = d.a.cols;
        float sum = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) sum += arena[at_view(d.a, r, j)];
        s0[tid] = sum;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        float mean = s0[0] / float(cols);
        __syncthreads();
        float vsum = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) {
            float diff = arena[at_view(d.a, r, j)] - mean;
            vsum += diff * diff;
        }
        s0[tid] = vsum;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        float inv = rsqrtf(s0[0] / float(cols) + d.p3);
        for (uint32_t j = tid; j < cols; j += 256u) {
            float norm = (arena[at_view(d.a, r, j)] - mean) * inv;
            float outv = norm * arena[at_view(d.b, 0u, j)] + arena[at_view(d.c, 0u, j)];
            store_checked(arena, d.dest, r, j, outv, fault);
        }
    } else if (op == 21u && d.aux_index == 0u) {
        uint32_t r = tg_id;
        uint32_t cols = d.a.cols;
        float sum = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) sum += arena[at_view(d.a, r, j)];
        s0[tid] = sum;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        float mean = s0[0] / float(cols);
        __syncthreads();
        float vsum = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) {
            float diff = arena[at_view(d.a, r, j)] - mean;
            vsum += diff * diff;
        }
        s0[tid] = vsum;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            __syncthreads();
        }
        float inv = rsqrtf(s0[0] / float(cols) + d.p3);
        __syncthreads();
        float gm = 0.0f, gnm = 0.0f;
        for (uint32_t j = tid; j < cols; j += 256u) {
            float norm_j = (arena[at_view(d.a, r, j)] - mean) * inv;
            float g_j = arena[at_view(d.c, r, j)] * arena[at_view(d.b, 0u, j)];
            gm += g_j;
            gnm += g_j * norm_j;
        }
        s0[tid] = gm;
        s1[tid] = gnm;
        __syncthreads();
        for (uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                s0[tid] += s0[tid + off];
                s1[tid] += s1[tid + off];
            }
            __syncthreads();
        }
        float g_mean = s0[0] / float(cols);
        float g_norm_mean = s1[0] / float(cols);
        for (uint32_t j = tid; j < cols; j += 256u) {
            float norm_c = (arena[at_view(d.a, r, j)] - mean) * inv;
            float g_c = arena[at_view(d.c, r, j)] * arena[at_view(d.b, 0u, j)];
            store_checked(arena, d.dest, r, j, inv * (g_c - g_mean - norm_c * g_norm_mean), fault);
        }
    } else if (op == 21u && d.aux_index == 1u) {
        uint32_t cols = d.a.cols;
        uint32_t col = tg_id * 256u + tid;
        float acc = 0.0f;
        for (uint32_t r = 0u; r < d.a.rows; r++) {
            float sum = 0.0f;
            for (uint32_t j = tid; j < cols; j += 256u) sum += arena[at_view(d.a, r, j)];
            s0[tid] = sum;
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tid < off) s0[tid] += s0[tid + off];
                __syncthreads();
            }
            float mean = s0[0] / float(cols);
            __syncthreads();
            float vsum = 0.0f;
            for (uint32_t j = tid; j < cols; j += 256u) {
                float diff = arena[at_view(d.a, r, j)] - mean;
                vsum += diff * diff;
            }
            s0[tid] = vsum;
            __syncthreads();
            for (uint32_t off = 128u; off > 0u; off >>= 1u) {
                if (tid < off) s0[tid] += s0[tid + off];
                __syncthreads();
            }
            float inv = rsqrtf(s0[0] / float(cols) + d.p3);
            __syncthreads();
            if (col < cols) {
                float norm = (arena[at_view(d.a, r, col)] - mean) * inv;
                acc += arena[at_view(d.c, r, col)] * norm;
            }
        }
        if (col < cols) store_checked(arena, d.dest, 0u, col, acc, fault);
    } else if (op == 25u) {
        uint32_t T = d.count, Dh = d.aux_index, D = d.n, H = D / Dh;
        uint32_t b = tg_id / H, h = tg_id % H;
        uint32_t b_base = b * T, h_off = h * Dh;
        uint32_t row_lane = tid >> 6u, d_lane = tid & 63u, r0 = row_lane << 6u;
        uint32_t steps = (T + 3u) >> 2u;
        for (uint32_t step = 0u; step < steps; step++) {
            uint32_t q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < T);
            uint32_t q_row = b_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY, l_val = 0.0f, o_acc = 0.0f;
            uint32_t max_k = min(T - 1u, (step << 2u) + 3u);
            for (uint32_t k_pos = 0u; k_pos <= max_k; k_pos++) {
                uint32_t k_row = b_base + k_pos;
                bool active = q_valid && (k_pos <= q_pos);
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) s0[r0 + d_lane] += s0[r0 + d_lane + off];
                    __syncthreads();
                }
                float score = s0[r0] * d.p0;
                __syncthreads();
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * alpha + w;
                    if (d_lane < Dh) {
                        float v_val = arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)];
                        o_acc = o_acc * alpha + w * v_val;
                    }
                    m_val = m_new;
                }
            }
            if (q_valid && d_lane < Dh) store_checked(arena, d.dest, q_row, h_off + d_lane, o_acc / l_val, fault);
        }
    } else if (op == 26u) {
        uint32_t T = d.count, Dh = d.aux_index, D = d.b.cols, H = D / Dh;
        uint32_t b = tg_id / H, h = tg_id % H;
        uint32_t b_base = b * T, h_off = h * Dh;
        uint32_t row_lane = tid >> 6u, d_lane = tid & 63u, r0 = row_lane << 6u;
        uint32_t steps = (T + 3u) >> 2u;
        for (uint32_t step = 0u; step < steps; step++) {
            uint32_t q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < T);
            uint32_t q_row = b_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float do_val = (q_valid && d_lane < Dh) ? arena[at_view(d.b, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY, l_val = 0.0f, ep_val = 0.0f;
            uint32_t max_k = min(T - 1u, (step << 2u) + 3u);
            for (uint32_t k_pos = 0u; k_pos <= max_k; k_pos++) {
                uint32_t k_row = b_base + k_pos;
                bool active = q_valid && (k_pos <= q_pos);
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    __syncthreads();
                }
                float score = s0[r0] * d.p0, dp = s1[r0];
                __syncthreads();
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * alpha + w;
                    ep_val = ep_val * alpha + w * dp;
                    m_val = m_new;
                }
            }
            float lse = m_val + logf(l_val);
            float d_mean = ep_val / l_val;
            if (q_valid && d_lane == 0u) { s_lse[q_pos] = lse; s_d[q_pos] = d_mean; }
            float dq_acc = 0.0f;
            for (uint32_t k_pos = 0u; k_pos <= max_k; k_pos++) {
                uint32_t k_row = b_base + k_pos;
                bool active = q_valid && (k_pos <= q_pos);
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    __syncthreads();
                }
                float sc_val = s0[r0], dp_val = s1[r0];
                __syncthreads();
                if (active && d_lane < Dh) {
                    float p = expf(sc_val * d.p0 - lse);
                    dq_acc += p * (dp_val - d_mean) * d.p0 * k_val;
                }
            }
            if (q_valid && d_lane < Dh) store_checked(arena, d.dest, q_row, h_off + d_lane, dq_acc, fault);
        }
        __syncthreads();
        for (uint32_t step = 0u; step < steps; step++) {
            uint32_t k_pos = (step << 2u) + row_lane;
            bool k_valid = (k_pos < T);
            uint32_t k_row = b_base + (k_valid ? k_pos : 0u);
            float k_val = (k_valid && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
            float v_val = (k_valid && d_lane < Dh) ? arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)] : 0.0f;
            float dk_acc = 0.0f, dv_acc = 0.0f;
            uint32_t min_q = step << 2u;
            for (uint32_t q_pos = min_q; q_pos < T; q_pos++) {
                uint32_t q_row = b_base + q_pos;
                bool active = k_valid && (q_pos >= k_pos);
                float q_val = (active && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
                float do_val = (active && d_lane < Dh) ? arena[at_view(d.b, q_row, h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    __syncthreads();
                }
                float sc_val = s0[r0], dp_val = s1[r0];
                __syncthreads();
                if (active && d_lane < Dh) {
                    float p = expf(sc_val * d.p0 - s_lse[q_pos]);
                    float ds = p * (dp_val - s_d[q_pos]) * d.p0;
                    dk_acc += ds * q_val;
                    dv_acc += p * do_val;
                }
            }
            if (k_valid && d_lane < Dh) {
                store_checked(arena, d.dest, k_row, D + h_off + d_lane, dk_acc, fault);
                store_checked(arena, d.dest, k_row, 2u * D + h_off + d_lane, dv_acc, fault);
            }
        }
    } else if (op == 28u) {
        uint32_t Tq = d.count, Tkv = d.ignore_index, Dh = d.aux_index, D = d.n, H = D / Dh;
        uint32_t b = tg_id / H, h = tg_id % H;
        uint32_t q_base = b * Tq, kv_base = b * Tkv, h_off = h * Dh;
        uint32_t row_lane = tid >> 6u, d_lane = tid & 63u, r0 = row_lane << 6u;
        uint32_t steps = (Tq + 3u) >> 2u;
        bool use_mask = (d.targets_offset != 0xFFFFFFFFu);
        for (uint32_t step = 0u; step < steps; step++) {
            uint32_t q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < Tq);
            uint32_t q_row = q_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY, l_val = 0.0f, o_acc = 0.0f;
            for (uint32_t k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint32_t k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) s0[r0 + d_lane] += s0[r0 + d_lane + off];
                    __syncthreads();
                }
                float score = s0[r0] * d.p0;
                __syncthreads();
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * alpha + w;
                    if (d_lane < Dh) {
                        float v_val = arena[at_view(d.b, k_row, D + h_off + d_lane)];
                        o_acc = o_acc * alpha + w * v_val;
                    }
                    m_val = m_new;
                }
            }
            if (q_valid && d_lane < Dh) store_checked(arena, d.dest, q_row, h_off + d_lane, o_acc / l_val, fault);
        }
    } else if (op == 29u) {
        uint32_t Tq = d.count, Tkv = d.ignore_index, Dh = d.aux_index, D = d.n, H = D / Dh;
        uint32_t b = tg_id / H, h = tg_id % H;
        uint32_t q_base = b * Tq, kv_base = b * Tkv, h_off = h * Dh;
        uint32_t row_lane = tid >> 6u, d_lane = tid & 63u, r0 = row_lane << 6u;
        uint32_t steps = (Tq + 3u) >> 2u;
        bool use_mask = (d.targets_offset != 0xFFFFFFFFu);
        for (uint32_t step = 0u; step < steps; step++) {
            uint32_t q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < Tq);
            uint32_t q_row = q_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float do_val = (q_valid && d_lane < Dh) ? arena[at_view(d.c, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY, l_val = 0.0f, ep_val = 0.0f;
            for (uint32_t k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint32_t k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    __syncthreads();
                }
                float score = s0[r0] * d.p0, dp = s1[r0];
                __syncthreads();
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * alpha + w;
                    ep_val = ep_val * alpha + w * dp;
                    m_val = m_new;
                }
            }
            float lse = m_val + logf(l_val);
            float d_mean = ep_val / l_val;
            float dq_acc = 0.0f;
            for (uint32_t k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint32_t k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    __syncthreads();
                }
                float sc_val = s0[r0], dp_val = s1[r0];
                __syncthreads();
                if (active && d_lane < Dh) {
                    float p = expf(sc_val * d.p0 - lse);
                    dq_acc += p * (dp_val - d_mean) * d.p0 * k_val;
                }
            }
            if (q_valid && d_lane < Dh) store_checked(arena, d.dest, q_row, h_off + d_lane, dq_acc, fault);
        }
    } else if (op == 30u) {
        uint32_t Tq = d.count, Tkv = d.ignore_index, Dh = d.aux_index, D = d.a.cols, H = D / Dh;
        uint32_t b = tg_id / H, h = tg_id % H;
        uint32_t q_base = b * Tq, kv_base = b * Tkv, h_off = h * Dh;
        uint32_t row_lane = tid >> 6u, d_lane = tid & 63u, r0 = row_lane << 6u;
        uint32_t q_steps = (Tq + 3u) >> 2u, kv_steps = (Tkv + 3u) >> 2u;
        bool use_mask = (d.targets_offset != 0xFFFFFFFFu);
        for (uint32_t step = 0u; step < q_steps; step++) {
            uint32_t q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < Tq);
            uint32_t q_row = q_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float do_val = (q_valid && d_lane < Dh) ? arena[at_view(d.c, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY, l_val = 0.0f, ep_val = 0.0f;
            for (uint32_t k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint32_t k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    __syncthreads();
                }
                float score = s0[r0] * d.p0, dp = s1[r0];
                __syncthreads();
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * alpha + w;
                    ep_val = ep_val * alpha + w * dp;
                    m_val = m_new;
                }
            }
            if (q_valid && d_lane == 0u) {
                s_lse[q_pos] = m_val + logf(l_val);
                s_d[q_pos] = ep_val / l_val;
            }
        }
        __syncthreads();
        for (uint32_t step = 0u; step < kv_steps; step++) {
            uint32_t k_pos = (step << 2u) + row_lane;
            bool k_valid = (k_pos < Tkv);
            uint32_t k_row = kv_base + (k_valid ? k_pos : 0u);
            bool k_pad = use_mask && k_valid && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
            bool k_act = k_valid && !k_pad;
            float k_val = (k_act && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
            float v_val = (k_act && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
            float dk_acc = 0.0f, dv_acc = 0.0f;
            for (uint32_t q_pos = 0u; q_pos < Tq; q_pos++) {
                uint32_t q_row = q_base + q_pos;
                float q_val = (k_act && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
                float do_val = (k_act && d_lane < Dh) ? arena[at_view(d.c, q_row, h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                __syncthreads();
                for (uint32_t off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    __syncthreads();
                }
                float sc_val = s0[r0], dp_val = s1[r0];
                __syncthreads();
                if (k_act && d_lane < Dh) {
                    float p = expf(sc_val * d.p0 - s_lse[q_pos]);
                    float ds = p * (dp_val - s_d[q_pos]) * d.p0;
                    dk_acc += ds * q_val;
                    dv_acc += p * do_val;
                }
            }
            if (k_valid && d_lane < Dh) {
                store_checked(arena, d.dest, k_row, h_off + d_lane, dk_acc, fault);
                store_checked(arena, d.dest, k_row, D + h_off + d_lane, dv_acc, fault);
            }
        }
    }
}

typedef struct {
    int device_id;
    char device_name[256];
    hipStream_t stream;
    rocblas_handle blas;
    float *host_arena;
    float *dev_arena;
    size_t arena_cap;
    uint32_t *host_targets;
    uint32_t *dev_targets;
    size_t targets_cap;
    size_t targets_len;
    rocblas_bfloat16 *dev_bf16;
    size_t bf16_cap;
    uint32_t *dev_fault;
} YGHipTrainContext;

extern "C" {

void *yg_train_ctx_create(const char *unused) {
    (void)unused;
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return NULL;
    YGHipTrainContext *ctx = (YGHipTrainContext *)calloc(1, sizeof(YGHipTrainContext));
    if (!ctx) return NULL;
    ctx->device_id = 0;
    if (hipSetDevice(ctx->device_id) != hipSuccess) { free(ctx); return NULL; }
    hipDeviceProp_t prop;
    memset(&prop, 0, sizeof(prop));
    hipGetDeviceProperties(&prop, ctx->device_id);
    snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", prop.name[0] ? prop.name : "AMD ROCm GPU");
    if (hipStreamCreate(&ctx->stream) != hipSuccess) { free(ctx); return NULL; }
    if (rocblas_create_handle(&ctx->blas) != rocblas_status_success) {
        hipStreamDestroy(ctx->stream); free(ctx); return NULL;
    }
    rocblas_set_stream(ctx->blas, ctx->stream);
    if (hipMalloc(&ctx->dev_fault, sizeof(uint32_t)) != hipSuccess) {
        rocblas_destroy_handle(ctx->blas); hipStreamDestroy(ctx->stream); free(ctx); return NULL;
    }
    return ctx;
}

void yg_train_ctx_destroy(void *raw_ctx) {
    if (!raw_ctx) return;
    YGHipTrainContext *ctx = (YGHipTrainContext *)raw_ctx;
    if (ctx->dev_fault) hipFree(ctx->dev_fault);
    if (ctx->dev_bf16) hipFree(ctx->dev_bf16);
    if (ctx->dev_targets) hipFree(ctx->dev_targets);
    if (ctx->host_targets) hipHostFree(ctx->host_targets);
    if (ctx->dev_arena) hipFree(ctx->dev_arena);
    if (ctx->host_arena) hipHostFree(ctx->host_arena);
    if (ctx->blas) rocblas_destroy_handle(ctx->blas);
    if (ctx->stream) hipStreamDestroy(ctx->stream);
    free(ctx);
}

const char *yg_train_device_name(void *raw_ctx) {
    return ((YGHipTrainContext *)raw_ctx)->device_name;
}

float *yg_train_ensure_arena(void *raw_ctx, size_t num_floats) {
    YGHipTrainContext *ctx = (YGHipTrainContext *)raw_ctx;
    size_t need = num_floats < 1024 ? 1024 : num_floats;
    if (need > ctx->arena_cap) {
        if (ctx->host_arena) hipHostFree(ctx->host_arena);
        if (ctx->dev_arena) hipFree(ctx->dev_arena);
        if (hipHostMalloc(&ctx->host_arena, need * sizeof(float), 0) != hipSuccess) return NULL;
        if (hipMalloc(&ctx->dev_arena, need * sizeof(float)) != hipSuccess) return NULL;
        ctx->arena_cap = need;
    }
    return ctx->host_arena;
}

uint32_t *yg_train_ensure_targets(void *raw_ctx, size_t num_u32) {
    YGHipTrainContext *ctx = (YGHipTrainContext *)raw_ctx;
    size_t need = num_u32 < 1024 ? 1024 : num_u32;
    if (need > ctx->targets_cap) {
        if (ctx->host_targets) hipHostFree(ctx->host_targets);
        if (ctx->dev_targets) hipFree(ctx->dev_targets);
        if (hipHostMalloc(&ctx->host_targets, need * sizeof(uint32_t), 0) != hipSuccess) return NULL;
        if (hipMalloc(&ctx->dev_targets, need * sizeof(uint32_t)) != hipSuccess) return NULL;
        ctx->targets_cap = need;
    }
    ctx->targets_len = num_u32;
    return ctx->host_targets;
}

int yg_train_upload_arena(void *raw_ctx, size_t offset, size_t count) {
    YGHipTrainContext *ctx = (YGHipTrainContext *)raw_ctx;
    if (!ctx || !ctx->dev_arena || count == 0) return 0;
    return hipMemcpyAsync(
        ctx->dev_arena + offset, ctx->host_arena + offset,
        count * sizeof(float), hipMemcpyHostToDevice, ctx->stream
    ) == hipSuccess ? 0 : -1;
}

int yg_train_download_arena(void *raw_ctx, size_t offset, size_t count) {
    YGHipTrainContext *ctx = (YGHipTrainContext *)raw_ctx;
    if (!ctx || !ctx->dev_arena || count == 0) return 0;
    return hipMemcpy(
        ctx->host_arena + offset, ctx->dev_arena + offset,
        count * sizeof(float), hipMemcpyDeviceToHost
    ) == hipSuccess ? 0 : -1;
}

int yg_train_execute_ops(void *raw_ctx, const YGTrainOp *ops, uint32_t num_ops) {
    YGHipTrainContext *ctx = (YGHipTrainContext *)raw_ctx;
    if (!ctx || !ctx->dev_arena || !ctx->dev_targets) return -1;

    if (ctx->targets_len > 0) {
        hipMemcpyAsync(
            ctx->dev_targets, ctx->host_targets,
            ctx->targets_len * sizeof(uint32_t), hipMemcpyHostToDevice, ctx->stream
        );
    }
    hipMemsetAsync(ctx->dev_fault, 0, sizeof(uint32_t), ctx->stream);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (uint32_t i = 0u; i < num_ops; i++) {
        const YGTrainOp *op = &ops[i];
        if (op->kind == 0u) {
            uint32_t total = op->u.point.m * op->u.point.n;
            if (total == 0u) continue;
            uint32_t op_code = op->u.point.op;
            if (op_code == 23u) {
                // O(BT*D) scatter atomicAdd instead of O(V*D*BT) scan
                hipMemsetAsync(
                    ctx->dev_arena + op->u.point.dest.offset, 0,
                    size_t(op->u.point.dest.rows) * size_t(op->u.point.dest.stride) * sizeof(float),
                    ctx->stream
                );
                uint32_t n_src = op->u.point.a.rows * op->u.point.a.cols;
                hipLaunchKernelGGL(
                    emb_bwd_scatter_f32, dim3((n_src + 255u) / 256u), dim3(256), 0, ctx->stream,
                    ctx->dev_arena, op->u.point, ctx->dev_targets
                );
                continue;
            }
            if (op_code == 14u) {
                // Row-parallel cross_entropy across BT blocks (1 block per row + atomicAdd)
                hipMemsetAsync(ctx->dev_arena + op->u.point.dest.offset, 0, sizeof(float), ctx->stream);
                hipLaunchKernelGGL(
                    ce_fwd_row_f32, dim3(op->u.point.a.rows), dim3(256), 0, ctx->stream,
                    ctx->dev_arena, op->u.point, ctx->dev_fault, ctx->dev_targets
                );
                continue;
            }
            if (op_code == 8u) {
                hipMemsetAsync(ctx->dev_arena + op->u.point.dest.offset, 0, sizeof(float), ctx->stream);
                uint32_t elems = op->u.point.a.rows * op->u.point.a.cols;
                uint32_t blocks = (elems + 255u) / 256u;
                if (blocks > 256u) blocks = 256u;
                if (blocks == 0u) blocks = 1u;
                hipLaunchKernelGGL(
                    sum_sq_multi_f32, dim3(blocks), dim3(256), 0, ctx->stream,
                    ctx->dev_arena, op->u.point, ctx->dev_fault
                );
                continue;
            }
            if (op_code == 21u && (op->u.point.aux_index == 1u || op->u.point.aux_index == 2u)) {
                uint32_t cols = op->u.point.dest.cols;
                uint32_t rows = (op->u.point.aux_index == 1u) ? op->u.point.a.rows : op->u.point.c.rows;
                uint32_t r_blocks = rows < 64u ? (rows ? rows : 1u) : 64u;
                uint32_t c_blocks = (cols + 255u) / 256u;
                hipMemsetAsync(ctx->dev_arena + op->u.point.dest.offset, 0, size_t(cols) * sizeof(float), ctx->stream);
                if (op->u.point.aux_index == 1u) {
                    hipLaunchKernelGGL(
                        ln_bwd_dgamma_multi_f32, dim3(r_blocks, c_blocks), dim3(256), 0, ctx->stream,
                        ctx->dev_arena, op->u.point, ctx->dev_fault
                    );
                } else {
                    hipLaunchKernelGGL(
                        ln_bwd_dbeta_multi_f32, dim3(r_blocks, c_blocks), dim3(256), 0, ctx->stream,
                        ctx->dev_arena, op->u.point, ctx->dev_fault
                    );
                }
                continue;
            }
            uint32_t fast_groups = 0u;
            if (op_code == 8u || op_code == 14u) {
                fast_groups = 1u;
            } else if (op_code == 15u || op_code == 20u || (op_code == 21u && op->u.point.aux_index == 0u)) {
                fast_groups = op->u.point.m;
            } else if (op_code == 21u && op->u.point.aux_index == 1u) {
                fast_groups = (op->u.point.n + 255u) / 256u;
            } else if ((op_code == 25u || op_code == 26u) && op->u.point.count > 0u && op->u.point.count <= 2048u && op->u.point.aux_index > 0u && op->u.point.aux_index <= 64u) {
                uint32_t T = op->u.point.count;
                uint32_t Dh = op->u.point.aux_index;
                uint32_t D = (op_code == 25u) ? op->u.point.n : op->u.point.b.cols;
                fast_groups = (op->u.point.m / T) * (D / Dh);
            } else if ((op_code == 28u || op_code == 29u || op_code == 30u) && op->u.point.count > 0u && op->u.point.count <= 2048u && op->u.point.ignore_index > 0u && op->u.point.aux_index > 0u && op->u.point.aux_index <= 64u) {
                uint32_t Tq = op->u.point.count;
                uint32_t Tkv = op->u.point.ignore_index;
                uint32_t Dh = op->u.point.aux_index;
                uint32_t D = (op_code == 30u) ? op->u.point.a.cols : op->u.point.n;
                uint32_t B = (op_code == 30u) ? (op->u.point.m / Tkv) : (op->u.point.m / Tq);
                fast_groups = B * (D / Dh);
            }
            if (fast_groups > 0u) {
                hipLaunchKernelGGL(
                    row_fast_f32, dim3(fast_groups), dim3(256), 0, ctx->stream,
                    ctx->dev_arena, op->u.point, ctx->dev_fault, ctx->dev_targets
                );
            } else {
                uint32_t blocks = (total + 255u) / 256u;
                hipLaunchKernelGGL(
                    point_f32, dim3(blocks), dim3(256), 0, ctx->stream,
                    ctx->dev_arena, op->u.point, ctx->dev_fault, ctx->dev_targets
                );
            }
        } else if (op->kind == 1u || op->kind == 2u) {
            const YGPointDims *d = &op->u.point;
            bool contiguous = (d->a.rows == d->m && d->a.cols == d->k &&
                               d->b.rows == d->k && d->b.cols == d->n &&
                               d->dest.rows == d->m && d->dest.cols == d->n);
            if (contiguous && op->kind == 1u) {
                // Row-major C[m,n] = A[m,k] @ B[k,n]  <=>  Col-major C^T[n,m] = B^T[n,k] @ A^T[k,m]
                rocblas_sgemm(
                    ctx->blas, rocblas_operation_none, rocblas_operation_none,
                    int(d->n), int(d->m), int(d->k),
                    &alpha,
                    ctx->dev_arena + d->b.offset, int(d->b.stride),
                    ctx->dev_arena + d->a.offset, int(d->a.stride),
                    &beta,
                    ctx->dev_arena + d->dest.offset, int(d->dest.stride)
                );
            } else if (contiguous && op->kind == 2u && d->a.stride == d->k && d->b.stride == d->n) {
                uint32_t elemsA = d->m * d->k;
                uint32_t elemsB = d->k * d->n;
                uint32_t offB = (elemsA + 15u) & ~15u;
                size_t need = size_t(offB) + size_t(elemsB);
                if (need > ctx->bf16_cap) {
                    if (ctx->dev_bf16) hipFree(ctx->dev_bf16);
                    size_t alloc = need < 4096 ? 4096 : need;
                    if (hipMalloc(&ctx->dev_bf16, alloc * sizeof(rocblas_bfloat16)) != hipSuccess) return -2;
                    ctx->bf16_cap = alloc;
                }
                hipLaunchKernelGGL(
                    cast_f32_to_bf16, dim3((elemsA + 255u) / 256u), dim3(256), 0, ctx->stream,
                    ctx->dev_arena, ctx->dev_bf16, d->a.offset, 0u, elemsA
                );
                hipLaunchKernelGGL(
                    cast_f32_to_bf16, dim3((elemsB + 255u) / 256u), dim3(256), 0, ctx->stream,
                    ctx->dev_arena, ctx->dev_bf16, d->b.offset, offB, elemsB
                );
                rocblas_gemm_ex(
                    ctx->blas, rocblas_operation_none, rocblas_operation_none,
                    int(d->n), int(d->m), int(d->k),
                    &alpha,
                    ctx->dev_bf16 + offB, rocblas_datatype_bf16_r, int(d->n),
                    ctx->dev_bf16, rocblas_datatype_bf16_r, int(d->k),
                    &beta,
                    ctx->dev_arena + d->dest.offset, rocblas_datatype_f32_r, int(d->dest.stride),
                    ctx->dev_arena + d->dest.offset, rocblas_datatype_f32_r, int(d->dest.stride),
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0
                );
            } else {
                dim3 block(16, 16);
                dim3 grid((d->n + 15u) / 16u, (d->m + 15u) / 16u);
                hipLaunchKernelGGL(
                    matmul_fallback_f32, grid, block, 0, ctx->stream,
                    ctx->dev_arena, *d, ctx->dev_fault
                );
            }
        } else if (op->kind == 3u) {
            if (op->u.conv.total == 0u) continue;
            uint32_t blocks = (op->u.conv.total + 255u) / 256u;
            hipLaunchKernelGGL(
                conv_f32, dim3(blocks), dim3(256), 0, ctx->stream,
                ctx->dev_arena, op->u.conv, ctx->dev_fault
            );
        }
    }

    if (hipStreamSynchronize(ctx->stream) != hipSuccess) return -3;
    uint32_t fault = 0u;
    hipMemcpy(&fault, ctx->dev_fault, sizeof(uint32_t), hipMemcpyDeviceToHost);
    return fault ? -4 : 0;
}

} // extern "C"
