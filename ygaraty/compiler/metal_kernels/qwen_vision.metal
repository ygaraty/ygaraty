#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Qwen2.5-VL / Qwen3.5 / Qwen4 Vision Encoder Metal Kernels
// ---------------------------------------------------------------------------

static inline float vision_group_sum(float v, uint tid, uint n, threadgroup float *sums) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) sums[tid >> 5u] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    uint groups = (n + 31u) >> 5u;
    for (uint i = 0u; i < groups; ++i) total += sums[i];
    return total;
}

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

// 1. Per-patch LayerNorm (flags=0) or RMSNorm (flags=1)
struct VisionNormParams {
    uint rows, dim, flags;
    float eps;
};

kernel void vision_layernorm(device const float *x [[buffer(0)]],
                             device const float *w [[buffer(1)]],
                             device const float *b [[buffer(2)]],
                             device float *out [[buffer(3)]],
                             constant VisionNormParams &p [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float sums[8];
    device const float *xr = x + ulong(row) * p.dim;
    device float *yr = out + ulong(row) * p.dim;
    float mean = 0.0f;
    if ((p.flags & 1u) == 0u) {
        float acc = 0.0f;
        for (uint i = tid; i < p.dim; i += 256u) acc += xr[i];
        mean = vision_group_sum(acc, tid, 256u, sums) / float(p.dim);
    }
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    float inv = rsqrt(vision_group_sum(sq, tid, 256u, sums) / float(p.dim) + p.eps);
    bool use_bias = (p.flags & 2u) != 0u;
    for (uint i = tid; i < p.dim; i += 256u) {
        float val = (xr[i] - mean) * inv * w[i];
        if (use_bias) val += b[i];
        yr[i] = val;
    }
}

// 2. General Linear Projection: out[n, m] = (flags&1 ? out[n, m] : 0) + (flags&2 ? bias[m] : 0) + dot(x[n], W[m])
struct VisionGemmParams {
    uint rows, outDim, inDim, flags;
};

kernel void vision_bf16_gemm(device const ushort *W [[buffer(0)]],
                             device const float *x [[buffer(1)]],
                             device const float *bias [[buffer(2)]],
                             device float *out [[buffer(3)]],
                             constant VisionGemmParams &p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint m = tg.x * 4u + simd;
    uint r = tg.y;
    if (m >= p.outDim || r >= p.rows) return;
    device const ushort *wr = W + ulong(m) * p.inDim;
    device const float *xr = x + ulong(r) * p.inDim;
    float acc = 0.0f;
    for (uint k = lane; k < p.inDim; k += 32u) {
        acc += bf16_to_f32(wr[k]) * xr[k];
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (p.flags & 2u) sum += bias[m];
        ulong dst = ulong(r) * p.outDim + m;
        out[dst] = (p.flags & 1u) ? (out[dst] + sum) : sum;
    }
}

kernel void vision_f32_gemm(device const float *W [[buffer(0)]],
                            device const float *x [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant VisionGemmParams &p [[buffer(4)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint m = tg.x * 4u + simd;
    uint r = tg.y;
    if (m >= p.outDim || r >= p.rows) return;
    device const float *wr = W + ulong(m) * p.inDim;
    device const float *xr = x + ulong(r) * p.inDim;
    float acc = 0.0f;
    for (uint k = lane; k < p.inDim; k += 32u) {
        acc += wr[k] * xr[k];
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (p.flags & 2u) sum += bias[m];
        ulong dst = ulong(r) * p.outDim + m;
        out[dst] = (p.flags & 1u) ? (out[dst] + sum) : sum;
    }
}

// 3. 2D Bilinearly Interpolated Learned Position Embedding (spatial-merge order)
struct VisionPosParams {
    uint gridH, gridW, mergeSize, baseSide, dim, pad0, pad1, pad2;
};

kernel void vision_add_pos_embd(device float *x [[buffer(0)]],
                                device const float *pos_emb [[buffer(1)]],
                                constant VisionPosParams &p [[buffer(2)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    uint patch = tg.x;
    uint total = p.gridH * p.gridW;
    if (patch >= total) return;
    uint m = p.mergeSize;
    uint m2 = m * m;
    uint block = patch / m2;
    uint inner = patch % m2;
    uint bw = p.gridW / m;
    uint gh = (block / bw) * m + (inner / m);
    uint gw = (block % bw) * m + (inner % m);

    float yf = (p.gridH > 1u) ? (float(gh) * float(p.baseSide - 1u) / float(p.gridH - 1u)) : 0.0f;
    float xf = (p.gridW > 1u) ? (float(gw) * float(p.baseSide - 1u) / float(p.gridW - 1u)) : 0.0f;
    uint y0 = uint(floor(yf)), x0 = uint(floor(xf));
    uint y1 = min(y0 + 1u, p.baseSide - 1u), x1 = min(x0 + 1u, p.baseSide - 1u);
    float wy = yf - float(y0), wx = xf - float(x0);

    ulong i00 = (ulong(y0) * p.baseSide + x0) * p.dim;
    ulong i01 = (ulong(y0) * p.baseSide + x1) * p.dim;
    ulong i10 = (ulong(y1) * p.baseSide + x0) * p.dim;
    ulong i11 = (ulong(y1) * p.baseSide + x1) * p.dim;
    device float *xr = x + ulong(patch) * p.dim;
    for (uint d = tid; d < p.dim; d += 256u) {
        float top = pos_emb[i00 + d] * (1.0f - wx) + pos_emb[i01 + d] * wx;
        float bot = pos_emb[i10 + d] * (1.0f - wx) + pos_emb[i11 + d] * wx;
        xr[d] += top * (1.0f - wy) + bot * wy;
    }
}

// 4. 2D Spatial NEOX RoPE applied in-place to fused QKV [N, 3, heads, headDim]
struct VisionRopeParams {
    uint gridH, gridW, mergeSize, heads, headDim;
    float theta;
    uint pad0, pad1;
};

kernel void vision_2d_rope(device float *qkv [[buffer(0)]],
                           constant VisionRopeParams &p [[buffer(1)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint patch = tg.y;
    uint total = p.gridH * p.gridW;
    if (patch >= total) return;
    uint h_slot = tg.x; // 0..heads-1 for Q, heads..2*heads-1 for K
    bool is_k = h_slot >= p.heads;
    uint head = is_k ? (h_slot - p.heads) : h_slot;
    uint d = p.headDim;
    uint half_d = d >> 1u;
    uint quarter = half_d >> 1u;
    if (tid >= half_d) return;

    uint m = p.mergeSize, m2 = m * m;
    uint block = patch / m2, inner = patch % m2;
    uint bw = p.gridW / m;
    uint gh = (block / bw) * m + (inner / m);
    uint gw = (block % bw) * m + (inner % m);

    uint axis_idx = (tid < quarter) ? tid : (tid - quarter);
    float pos = (tid < quarter) ? float(gh) : float(gw);
    float angle = pos * pow(p.theta, -float(2u * axis_idx) / float(half_d));
    float cs;
    float sn = sincos(angle, cs);

    ulong base = ((ulong(patch) * 3u + (is_k ? 1u : 0u)) * p.heads + head) * d;
    float x0 = qkv[base + tid];
    float x1 = qkv[base + tid + half_d];
    qkv[base + tid] = x0 * cs - x1 * sn;
    qkv[base + tid + half_d] = x1 * cs + x0 * sn;
}

// 5. Non-Causal Bidirectional Multi-Head Self-Attention over fused QKV [N, 3, heads, headDim]
struct VisionAttnParams {
    uint nPatches, heads, headDim;
    float scale;
};

kernel void vision_bidir_attn(device const float *qkv [[buffer(0)]],
                              device float *out [[buffer(1)]],
                              constant VisionAttnParams &p [[buffer(2)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint head = tg.x;
    uint q_idx = tg.y;
    if (head >= p.heads || q_idx >= p.nPatches) return;
    uint d = p.headDim;
    ulong q_base = ((ulong(q_idx) * 3u) * p.heads + head) * d;
    float q_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_elem = (d + 31u) >> 5u;
    for (uint e = 0u; e < n_elem; ++e) {
        uint idx = lane + e * 32u;
        if (idx < d) q_local[e] = qkv[q_base + idx];
    }
    float high = -INFINITY, den = 0.0f;
    for (uint k_idx = 0u; k_idx < p.nPatches; ++k_idx) {
        ulong k_base = ((ulong(k_idx) * 3u + 1u) * p.heads + head) * d;
        ulong v_base = ((ulong(k_idx) * 3u + 2u) * p.heads + head) * d;
        float dot_part = 0.0f;
        for (uint e = 0u; e < n_elem; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) dot_part += q_local[e] * qkv[k_base + idx];
        }
        float score = simd_sum(dot_part) * p.scale;
        float next = max(high, score);
        float prev = exp(high - next);
        float w = exp(score - next);
        for (uint e = 0u; e < n_elem; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) acc[e] = acc[e] * prev + w * qkv[v_base + idx];
        }
        den = den * prev + w;
        high = next;
    }
    ulong out_base = (ulong(q_idx) * p.heads + head) * d;
    float inv_den = 1.0f / den;
    for (uint e = 0u; e < n_elem; ++e) {
        uint idx = lane + e * 32u;
        if (idx < d) out[out_base + idx] = acc[e] * inv_den;
    }
}

// 6. In-place tanh-approx GELU
struct VisionGeluParams {
    uint total, pad0, pad1, pad2;
};

kernel void vision_gelu(device float *x [[buffer(0)]],
                        constant VisionGeluParams &p [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total) return;
    float v = x[gid];
    float c = 0.7978845608f * (v + 0.044715f * v * v * v);
    x[gid] = 0.5f * v * (1.0f + tanh(c));
}
