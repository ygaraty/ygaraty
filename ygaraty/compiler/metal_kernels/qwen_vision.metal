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
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
//    vision_bf16_gemm uses 32x32x32 simdgroup_float8x8 hardware matrix tiles (4 simdgroups = 128 threads).
struct VisionGemmParams {
    uint rows, outDim, inDim, flags;
};

kernel void vision_bf16_gemm(device const ushort *W [[buffer(0)]],
                             device const float *x [[buffer(1)]],
                             device const float *bias [[buffer(2)]],
                             device float *out [[buffer(3)]],
                             constant VisionGemmParams &p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]]) {
    uint n0 = tg.x * 32u; // outDim tile start
    uint m0 = tg.y * 32u; // rows (patch) tile start
    if (n0 >= p.outDim || m0 >= p.rows) return;

    threadgroup float As[32][32]; // [m_local][k_local]
    threadgroup float Bs[32][32]; // [k_local][n_local]

    uint sg_m = (simd >> 1u) * 16u;
    uint sg_n = (simd & 1u) * 16u;

    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.inDim; k0 += 32u) {
        // 128 threads load 32x32 = 1024 elements (8 elements per thread)
        for (uint e = 0u; e < 8u; ++e) {
            uint idx = tid + e * 128u;
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gr = m0 + r;
            uint gk = k0 + c;
            As[r][c] = (gr < p.rows && gk < p.inDim) ? x[ulong(gr) * p.inDim + gk] : 0.0f;

            uint gn = n0 + r; // W is [outDim, inDim], store transposed into Bs[c][r]
            Bs[c][r] = (gn < p.outDim && gk < p.inDim) ? bf16_to_f32(W[ulong(gn) * p.inDim + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A0, A1, B0, B1;
            simdgroup_load(A0, &As[sg_m][kk], 32);
            simdgroup_load(A1, &As[sg_m + 8u][kk], 32);
            simdgroup_load(B0, &Bs[kk][sg_n], 32);
            simdgroup_load(B1, &Bs[kk][sg_n + 8u], 32);
            simdgroup_multiply_accumulate(C00, A0, B0, C00);
            simdgroup_multiply_accumulate(C01, A0, B1, C01);
            simdgroup_multiply_accumulate(C10, A1, B0, C10);
            simdgroup_multiply_accumulate(C11, A1, B1, C11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As[32][32] to stage C tile, then apply bias / residual and store cleanly with bounds checks.
    simdgroup_store(C00, &As[sg_m][sg_n], 32);
    simdgroup_store(C01, &As[sg_m][sg_n + 8u], 32);
    simdgroup_store(C10, &As[sg_m + 8u][sg_n], 32);
    simdgroup_store(C11, &As[sg_m + 8u][sg_n + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool add = (p.flags & 1u) != 0u;
    bool use_bias = (p.flags & 2u) != 0u;
    for (uint e = 0u; e < 8u; ++e) {
        uint idx = tid + e * 128u;
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint gr = m0 + r;
        uint gn = n0 + c;
        if (gr < p.rows && gn < p.outDim) {
            float val = As[r][c] + (use_bias ? bias[gn] : 0.0f);
            ulong dst = ulong(gr) * p.outDim + gn;
            out[dst] = add ? (out[dst] + val) : val;
        }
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
    uint r0 = tg.y * 4u;
    if (m >= p.outDim || r0 >= p.rows) return;
    uint nr = min(4u, p.rows - r0);
    uint k4 = p.inDim >> 2u;
    device const float4 *wr4 = reinterpret_cast<device const float4 *>(W + ulong(m) * p.inDim);
    device const float4 *x0 = reinterpret_cast<device const float4 *>(x + ulong(r0) * p.inDim);
    device const float4 *x1 = reinterpret_cast<device const float4 *>(x + ulong(min(r0 + 1u, p.rows - 1u)) * p.inDim);
    device const float4 *x2 = reinterpret_cast<device const float4 *>(x + ulong(min(r0 + 2u, p.rows - 1u)) * p.inDim);
    device const float4 *x3 = reinterpret_cast<device const float4 *>(x + ulong(min(r0 + 3u, p.rows - 1u)) * p.inDim);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane; k < k4; k += 32u) {
        float4 wv = wr4[k];
        a0 += dot(wv, x0[k]);
        if (nr > 1u) a1 += dot(wv, x1[k]);
        if (nr > 2u) a2 += dot(wv, x2[k]);
        if (nr > 3u) a3 += dot(wv, x3[k]);
    }
    float bval = (p.flags & 2u) ? bias[m] : 0.0f;
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        bool add = (p.flags & 1u) != 0u;
        ulong d0 = ulong(r0) * p.outDim + m;
        out[d0] = add ? (out[d0] + s0 + bval) : (s0 + bval);
        if (nr > 1u) { ulong d1 = d0 + p.outDim; out[d1] = add ? (out[d1] + s1 + bval) : (s1 + bval); }
        if (nr > 2u) { ulong d2 = d0 + 2u * p.outDim; out[d2] = add ? (out[d2] + s2 + bval) : (s2 + bval); }
        if (nr > 3u) { ulong d3 = d0 + 3u * p.outDim; out[d3] = add ? (out[d3] + s3 + bval) : (s3 + bval); }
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

// 5. Non-Causal Bidirectional Multi-Head Self-Attention (4 query rows per SIMD group, reusing each K/V load 4x)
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
    uint q0 = tg.y * 4u;
    if (head >= p.heads || q0 >= p.nPatches) return;
    uint nq = min(4u, p.nPatches - q0);
    uint d = p.headDim;
    uint n_elem = (d + 31u) >> 5u;

    float ql[4][4];
    float acc[4][4];
    float high[4];
    float den[4];
    for (uint r = 0u; r < nq; ++r) {
        ulong qb = ((ulong(q0 + r) * 3u) * p.heads + head) * d;
        high[r] = 0.0f;
        den[r] = 0.0f;
        for (uint e = 0u; e < n_elem; ++e) {
            uint idx = lane + e * 32u;
            ql[r][e] = (idx < d) ? qkv[qb + idx] : 0.0f;
            acc[r][e] = 0.0f;
        }
    }
    for (uint k_idx = 0u; k_idx < p.nPatches; ++k_idx) {
        ulong k_base = ((ulong(k_idx) * 3u + 1u) * p.heads + head) * d;
        ulong v_base = ((ulong(k_idx) * 3u + 2u) * p.heads + head) * d;
        float kv[4], vv[4];
        for (uint e = 0u; e < n_elem; ++e) {
            uint idx = lane + e * 32u;
            kv[e] = (idx < d) ? qkv[k_base + idx] : 0.0f;
            vv[e] = (idx < d) ? qkv[v_base + idx] : 0.0f;
        }
        for (uint r = 0u; r < nq; ++r) {
            float dp = 0.0f;
            for (uint e = 0u; e < n_elem; ++e) dp += ql[r][e] * kv[e];
            float score = simd_sum(dp) * p.scale;
            if (k_idx == 0u) {
                high[r] = score;
                den[r] = 1.0f;
                for (uint e = 0u; e < n_elem; ++e) acc[r][e] = vv[e];
            } else {
                float next = max(high[r], score);
                float prev = exp(high[r] - next);
                float w = exp(score - next);
                for (uint e = 0u; e < n_elem; ++e) acc[r][e] = acc[r][e] * prev + w * vv[e];
                den[r] = den[r] * prev + w;
                high[r] = next;
            }
        }
    }
    for (uint r = 0u; r < nq; ++r) {
        ulong out_base = (ulong(q0 + r) * p.heads + head) * d;
        float inv_den = 1.0f / den[r];
        for (uint e = 0u; e < n_elem; ++e) {
            uint idx = lane + e * 32u;
            if (idx < d) out[out_base + idx] = acc[r][e] * inv_den;
        }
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
    float vc = clamp(v, -10.0f, 10.0f);
    float c = clamp(0.7978845608f * (vc + 0.044715f * vc * vc * vc), -15.0f, 15.0f);
    x[gid] = 0.5f * v * (1.0f + tanh(c));
}
