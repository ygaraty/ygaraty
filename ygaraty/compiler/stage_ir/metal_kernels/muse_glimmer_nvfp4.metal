#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Muse-Glimmer-1.5-30B-NVFP4 Metal Kernels (W4A16 NVFP4 + Hybrid GQA/NoPE)
// ============================================================================
// NVFP4 packing (NVIDIA ModelOpt):
//   - weight:         uint8 [rows, K / 2], low nibble = 2*k, high nibble = 2*k+1
//   - weight_scale:   uint8 [rows, K / 16], FP8 E4M3FN per-16-element block scale
//   - weight_scale_2: float [1], per-tensor global scale (amax / 2688.0)
//   - Dequantized weight = FP4_E2M1[nibble] * FP8_E4M3FN[scale] * weight_scale_2[0]

constant float MUSE_FP4_E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float muse_e4m3_to_f32(uchar b) {
    uint sign = (b & 0x80u) << 24u;
    uint exp  = (b >> 3u) & 0x0Fu;
    uint mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        // Subnormal: mant * 2^-9
        float v = float(mant) * 0.001953125f;
        return (b & 0x80u) ? -v : v;
    }
    // Normal: bias 7 -> IEEE-754 f32 bias 127 (+120)
    uint f32_bits = sign | ((exp + 120u) << 23u) | (mant << 20u);
    return as_type<float>(f32_bits);
}

static inline float muse_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

static inline float muse_group_sum128(float v, uint tid, threadgroup float *sums) {
    float part = simd_sum(v);
    if ((tid & 31u) == 0u) sums[tid >> 5u] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sums[0] + sums[1] + sums[2] + sums[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// ---------------------------------------------------------------------------
// 1. NVFP4 Token Embedding Gather + Weightless RMSNorm (Muse-Glimmer)
//    Grid: (T, 1, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct MuseEmbedParams {
    uint hidden;
    uint seqLen;
    float eps;
    uint pad1;
};

kernel void muse_embed_nvfp4(device const uint *ids [[buffer(0)]],
                             device const uchar *W [[buffer(1)]],
                             device const uchar *S [[buffer(2)]],
                             device const float *S2 [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant MuseEmbedParams &p [[buffer(5)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint tok_idx = tg;
    if (tok_idx >= p.seqLen) return;
    uint tok = ids[tok_idx];
    uint half_h = p.hidden >> 1u;
    uint n_blks = p.hidden >> 4u;
    float s2 = S2[0];
    device float *dst = out + ulong(tok_idx) * p.hidden;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint col = tid; col < p.hidden; col += 128u) {
        uchar packed = W[ulong(tok) * half_h + (col >> 1u)];
        uchar nib = (col & 1u) ? (packed >> 4u) : (packed & 0x0Fu);
        uchar sc_b = S[ulong(tok) * n_blks + (col >> 4u)];
        float val = MUSE_FP4_E2M1[nib] * muse_e4m3_to_f32(sc_b) * s2;
        dst[col] = val;
        sq += val * val;
    }
    if (p.eps >= 0.0f) {
        float inv = rsqrt(muse_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
        for (uint col = tid; col < p.hidden; col += 128u) {
            dst[col] *= inv;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. BF16 RMSNorm (decode T=1 or batched prefill T)
//    Grid: (T, 1, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct MuseNormParams {
    uint hidden;
    uint seqLen;
    float eps;
    uint pad0;
};

kernel void muse_rms_norm_bf16(device const float *src [[buffer(0)]],
                               device const ushort *w [[buffer(1)]],
                               device float *dst [[buffer(2)]],
                               constant MuseNormParams &p [[buffer(3)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= p.seqLen) return;
    device const float *x = src + ulong(tg) * p.hidden;
    device float *y = dst + ulong(tg) * p.hidden;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrt(muse_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        y[i] = x[i] * inv * (1.0f + muse_bf16_to_f32(w[i]));
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Post-Branch BF16 RMSNorm + Residual Add:
//      residual[t, i] += rms_norm(branch[t, :], w_post, post_eps)[i]
//    Grid: (T, 1, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_rms_norm_add_bf16(device const float *branch [[buffer(0)]],
                                   device const ushort *w [[buffer(1)]],
                                   device float *residual [[buffer(2)]],
                                   constant MuseNormParams &p [[buffer(3)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= p.seqLen) return;
    device const float *b = branch + ulong(tg) * p.hidden;
    device float *r = residual + ulong(tg) * p.hidden;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float v = b[i];
        sq += v * v;
    }
    float inv = rsqrt(muse_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        r[i] += b[i] * inv * (1.0f + muse_bf16_to_f32(w[i]));
    }
}

// ---------------------------------------------------------------------------
// 4. Vectorized NVFP4 W4A16 Matrix-Vector / Batched Projection
//    Uses 64-bit uint2 weight loads + 128-bit float4 activation loads.
//    4 rows per threadgroup (1 SIMD group of 32 lanes per row).
//    Grid: (ceildiv(rows, 4), T, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct MuseMatvecParams {
    uint rows;
    uint cols;      // must be a multiple of 16
    uint seqLen;
    uint dstStride; // output stride per token (usually rows)
};

static inline float muse_nvfp4_block_dot(uint2 w2, device const float4 *xb) {
    uint w0 = w2.x;
    uint w1 = w2.y;
    float4 v0 = float4(
        MUSE_FP4_E2M1[w0 & 0x0Fu],
        MUSE_FP4_E2M1[(w0 >> 4u) & 0x0Fu],
        MUSE_FP4_E2M1[(w0 >> 8u) & 0x0Fu],
        MUSE_FP4_E2M1[(w0 >> 12u) & 0x0Fu]
    );
    float4 v1 = float4(
        MUSE_FP4_E2M1[(w0 >> 16u) & 0x0Fu],
        MUSE_FP4_E2M1[(w0 >> 20u) & 0x0Fu],
        MUSE_FP4_E2M1[(w0 >> 24u) & 0x0Fu],
        MUSE_FP4_E2M1[(w0 >> 28u) & 0x0Fu]
    );
    float4 v2 = float4(
        MUSE_FP4_E2M1[w1 & 0x0Fu],
        MUSE_FP4_E2M1[(w1 >> 4u) & 0x0Fu],
        MUSE_FP4_E2M1[(w1 >> 8u) & 0x0Fu],
        MUSE_FP4_E2M1[(w1 >> 12u) & 0x0Fu]
    );
    float4 v3 = float4(
        MUSE_FP4_E2M1[(w1 >> 16u) & 0x0Fu],
        MUSE_FP4_E2M1[(w1 >> 20u) & 0x0Fu],
        MUSE_FP4_E2M1[(w1 >> 24u) & 0x0Fu],
        MUSE_FP4_E2M1[(w1 >> 28u) & 0x0Fu]
    );
    return dot(v0, xb[0]) + dot(v1, xb[1]) + dot(v2, xb[2]) + dot(v3, xb[3]);
}

kernel void muse_matvec_nvfp4(device const uint2 *W [[buffer(0)]],
                              device const uchar *S [[buffer(1)]],
                              device const float *S2 [[buffer(2)]],
                              device const float4 *X [[buffer(3)]],
                              device float *Y [[buffer(4)]],
                              constant MuseMatvecParams &p [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tg.x * 4u + sg;
    uint tok = tg.y;
    if (row >= p.rows || tok >= p.seqLen) return;

    uint n_blks = p.cols >> 4u;
    device const uint2 *w_row = W + ulong(row) * n_blks;
    device const uchar *s_row = S + ulong(row) * n_blks;
    device const float4 *x_tok = X + ulong(tok) * (p.cols >> 2u);

    float acc = 0.0f;
    for (uint blk = lane; blk < n_blks; blk += 32u) {
        float sc = muse_e4m3_to_f32(s_row[blk]);
        float blk_sum = muse_nvfp4_block_dot(w_row[blk], x_tok + (blk << 2u));
        acc = fma(blk_sum, sc, acc);
    }

    float total = simd_sum(acc) * S2[0];
    if (lane == 0u) {
        Y[ulong(tok) * p.dstStride + row] = total;
    }
}

// ---------------------------------------------------------------------------
// 4b. Fused NVFP4 MLP Gate + Up + SwiGLU:
//       Y[tok, row] = silu(dot(Wg[row], X[tok])) * dot(Wu[row], X[tok])
//     Reads X once, avoids intermediate mlp_gate & mlp_up global buffers.
//     Grid: (ceildiv(rows, 4), T, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_mlp_gate_up_swiglu_nvfp4(device const uint2 *Wg [[buffer(0)]],
                                          device const uchar *Sg [[buffer(1)]],
                                          device const float *S2g [[buffer(2)]],
                                          device const uint2 *Wu [[buffer(3)]],
                                          device const uchar *Su [[buffer(4)]],
                                          device const float *S2u [[buffer(5)]],
                                          device const float4 *X [[buffer(6)]],
                                          device float *Y [[buffer(7)]],
                                          constant MuseMatvecParams &p [[buffer(8)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tg.x * 4u + sg;
    uint tok = tg.y;
    if (row >= p.rows || tok >= p.seqLen) return;

    uint n_blks = p.cols >> 4u;
    device const uint2 *wg_row = Wg + ulong(row) * n_blks;
    device const uchar *sg_row = Sg + ulong(row) * n_blks;
    device const uint2 *wu_row = Wu + ulong(row) * n_blks;
    device const uchar *su_row = Su + ulong(row) * n_blks;
    device const float4 *x_tok = X + ulong(tok) * (p.cols >> 2u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint blk = lane; blk < n_blks; blk += 32u) {
        device const float4 *xb = x_tok + (blk << 2u);
        float4 x0 = xb[0];
        float4 x1 = xb[1];
        float4 x2 = xb[2];
        float4 x3 = xb[3];

        uint2 g2 = wg_row[blk];
        float g_sum =
            dot(float4(MUSE_FP4_E2M1[g2.x & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 4u) & 0x0Fu],
                       MUSE_FP4_E2M1[(g2.x >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 12u) & 0x0Fu]), x0) +
            dot(float4(MUSE_FP4_E2M1[(g2.x >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 20u) & 0x0Fu],
                       MUSE_FP4_E2M1[(g2.x >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 28u) & 0x0Fu]), x1) +
            dot(float4(MUSE_FP4_E2M1[g2.y & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 4u) & 0x0Fu],
                       MUSE_FP4_E2M1[(g2.y >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 12u) & 0x0Fu]), x2) +
            dot(float4(MUSE_FP4_E2M1[(g2.y >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 20u) & 0x0Fu],
                       MUSE_FP4_E2M1[(g2.y >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 28u) & 0x0Fu]), x3);
        acc_g = fma(g_sum, muse_e4m3_to_f32(sg_row[blk]), acc_g);

        uint2 u2 = wu_row[blk];
        float u_sum =
            dot(float4(MUSE_FP4_E2M1[u2.x & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 4u) & 0x0Fu],
                       MUSE_FP4_E2M1[(u2.x >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 12u) & 0x0Fu]), x0) +
            dot(float4(MUSE_FP4_E2M1[(u2.x >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 20u) & 0x0Fu],
                       MUSE_FP4_E2M1[(u2.x >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 28u) & 0x0Fu]), x1) +
            dot(float4(MUSE_FP4_E2M1[u2.y & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 4u) & 0x0Fu],
                       MUSE_FP4_E2M1[(u2.y >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 12u) & 0x0Fu]), x2) +
            dot(float4(MUSE_FP4_E2M1[(u2.y >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 20u) & 0x0Fu],
                       MUSE_FP4_E2M1[(u2.y >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 28u) & 0x0Fu]), x3);
        acc_u = fma(u_sum, muse_e4m3_to_f32(su_row[blk]), acc_u);
    }

    float g = simd_sum(acc_g) * S2g[0];
    float u = simd_sum(acc_u) * S2u[0];
    if (lane == 0u) {
        Y[ulong(tok) * p.dstStride + row] = (g / (1.0f + exp(-g))) * u;
    }
}

// ---------------------------------------------------------------------------
// 4c. 8-Token Register-Tiled NVFP4 Prefill GEMM
//     Loads each NVFP4 weight block ONCE and reuses across up to 8 tokens.
//     Grid: (ceildiv(rows, 4), ceildiv(seqLen, 8), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_gemm_nvfp4(device const uint2 *W [[buffer(0)]],
                            device const uchar *S [[buffer(1)]],
                            device const float *S2 [[buffer(2)]],
                            device const float4 *X [[buffer(3)]],
                            device float *Y [[buffer(4)]],
                            constant MuseMatvecParams &p [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tg.x * 4u + sg;
    uint t_base = tg.y * 8u;
    if (row >= p.rows || t_base >= p.seqLen) return;

    uint n_toks = min(8u, p.seqLen - t_base);
    uint n_blks = p.cols >> 4u;
    uint x_stride = p.cols >> 2u;
    device const uint2 *w_row = W + ulong(row) * n_blks;
    device const uchar *s_row = S + ulong(row) * n_blks;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = lane; blk < n_blks; blk += 32u) {
        float sc = muse_e4m3_to_f32(s_row[blk]);
        uint2 w2 = w_row[blk];
        uint w0 = w2.x, w1 = w2.y;
        float4 v0 = float4(MUSE_FP4_E2M1[w0 & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 4u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w0 >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 12u) & 0x0Fu]) * sc;
        float4 v1 = float4(MUSE_FP4_E2M1[(w0 >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 20u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w0 >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 28u) & 0x0Fu]) * sc;
        float4 v2 = float4(MUSE_FP4_E2M1[w1 & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 4u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w1 >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 12u) & 0x0Fu]) * sc;
        float4 v3 = float4(MUSE_FP4_E2M1[(w1 >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 20u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w1 >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 28u) & 0x0Fu]) * sc;
        uint b_off = blk << 2u;
        for (uint t = 0u; t < n_toks; ++t) {
            device const float4 *xb = X + ulong(t_base + t) * x_stride + b_off;
            acc[t] += dot(v0, xb[0]) + dot(v1, xb[1]) + dot(v2, xb[2]) + dot(v3, xb[3]);
        }
    }

    float s2 = S2[0];
    for (uint t = 0u; t < n_toks; ++t) {
        float tot = simd_sum(acc[t]) * s2;
        if (lane == 0u) {
            Y[ulong(t_base + t) * p.dstStride + row] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 4d. 8-Token Register-Tiled Fused MLP Gate + Up + SwiGLU Prefill GEMM
//     Grid: (ceildiv(rows, 4), ceildiv(seqLen, 8), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_mlp_gate_up_swiglu_gemm_nvfp4(device const uint2 *Wg [[buffer(0)]],
                                               device const uchar *Sg [[buffer(1)]],
                                               device const float *S2g [[buffer(2)]],
                                               device const uint2 *Wu [[buffer(3)]],
                                               device const uchar *Su [[buffer(4)]],
                                               device const float *S2u [[buffer(5)]],
                                               device const float4 *X [[buffer(6)]],
                                               device float *Y [[buffer(7)]],
                                               constant MuseMatvecParams &p [[buffer(8)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tg.x * 4u + sg;
    uint t_base = tg.y * 8u;
    if (row >= p.rows || t_base >= p.seqLen) return;

    uint n_toks = min(8u, p.seqLen - t_base);
    uint n_blks = p.cols >> 4u;
    uint x_stride = p.cols >> 2u;
    device const uint2 *wg_row = Wg + ulong(row) * n_blks;
    device const uchar *sg_row = Sg + ulong(row) * n_blks;
    device const uint2 *wu_row = Wu + ulong(row) * n_blks;
    device const uchar *su_row = Su + ulong(row) * n_blks;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = lane; blk < n_blks; blk += 32u) {
        float scg = muse_e4m3_to_f32(sg_row[blk]);
        uint2 g2 = wg_row[blk];
        float4 gv0 = float4(MUSE_FP4_E2M1[g2.x & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 4u) & 0x0Fu],
                            MUSE_FP4_E2M1[(g2.x >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 12u) & 0x0Fu]) * scg;
        float4 gv1 = float4(MUSE_FP4_E2M1[(g2.x >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 20u) & 0x0Fu],
                            MUSE_FP4_E2M1[(g2.x >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(g2.x >> 28u) & 0x0Fu]) * scg;
        float4 gv2 = float4(MUSE_FP4_E2M1[g2.y & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 4u) & 0x0Fu],
                            MUSE_FP4_E2M1[(g2.y >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 12u) & 0x0Fu]) * scg;
        float4 gv3 = float4(MUSE_FP4_E2M1[(g2.y >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 20u) & 0x0Fu],
                            MUSE_FP4_E2M1[(g2.y >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(g2.y >> 28u) & 0x0Fu]) * scg;

        float scu = muse_e4m3_to_f32(su_row[blk]);
        uint2 u2 = wu_row[blk];
        float4 uv0 = float4(MUSE_FP4_E2M1[u2.x & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 4u) & 0x0Fu],
                            MUSE_FP4_E2M1[(u2.x >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 12u) & 0x0Fu]) * scu;
        float4 uv1 = float4(MUSE_FP4_E2M1[(u2.x >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 20u) & 0x0Fu],
                            MUSE_FP4_E2M1[(u2.x >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(u2.x >> 28u) & 0x0Fu]) * scu;
        float4 uv2 = float4(MUSE_FP4_E2M1[u2.y & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 4u) & 0x0Fu],
                            MUSE_FP4_E2M1[(u2.y >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 12u) & 0x0Fu]) * scu;
        float4 uv3 = float4(MUSE_FP4_E2M1[(u2.y >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 20u) & 0x0Fu],
                            MUSE_FP4_E2M1[(u2.y >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(u2.y >> 28u) & 0x0Fu]) * scu;

        uint b_off = blk << 2u;
        for (uint t = 0u; t < n_toks; ++t) {
            device const float4 *xb = X + ulong(t_base + t) * x_stride + b_off;
            float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
            acc_g[t] += dot(gv0, x0) + dot(gv1, x1) + dot(gv2, x2) + dot(gv3, x3);
            acc_u[t] += dot(uv0, x0) + dot(uv1, x1) + dot(uv2, x2) + dot(uv3, x3);
        }
    }

    float s2g = S2g[0], s2u = S2u[0];
    for (uint t = 0u; t < n_toks; ++t) {
        float g = simd_sum(acc_g[t]) * s2g;
        float u = simd_sum(acc_u[t]) * s2u;
        if (lane == 0u) {
            Y[ulong(t_base + t) * p.dstStride + row] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

// ---------------------------------------------------------------------------
// 4e. Fused Q + K + V + Gate NVFP4 Projection (1 dispatch instead of 4!)
//     Supports both T=1 decode and 8-token tiled prefill!
//     Grid: (ceildiv(qDim + 2*kvDim + qDim, 4), ceildiv(seqLen, 8), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct MuseQkvgParams {
    uint qDim;
    uint kvDim;
    uint cols;
    uint seqLen;
};

kernel void muse_qkvg_nvfp4(device const uint2 *Wq [[buffer(0)]],
                            device const uchar *Sq [[buffer(1)]],
                            device const float *S2q [[buffer(2)]],
                            device const uint2 *Wk [[buffer(3)]],
                            device const uchar *Sk [[buffer(4)]],
                            device const float *S2k [[buffer(5)]],
                            device const uint2 *Wv [[buffer(6)]],
                            device const uchar *Sv [[buffer(7)]],
                            device const float *S2v [[buffer(8)]],
                            device const uint2 *Wg [[buffer(9)]],
                            device const uchar *Sg [[buffer(10)]],
                            device const float *S2g [[buffer(11)]],
                            device const float4 *X [[buffer(12)]],
                            device float *Q_out [[buffer(13)]],
                            device float *K_out [[buffer(14)]],
                            device float *V_out [[buffer(15)]],
                            device float *G_out [[buffer(16)]],
                            constant MuseQkvgParams &p [[buffer(17)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint g_row = tg.x * 4u + sg;
    uint t_base = tg.y * 8u;
    uint total_rows = 2u * p.qDim + 2u * p.kvDim;
    if (g_row >= total_rows || t_base >= p.seqLen) return;

    device const uint2 *W;
    device const uchar *S;
    device const float *S2;
    device float *Y;
    uint row;
    uint stride;
    if (g_row < p.qDim) {
        W = Wq; S = Sq; S2 = S2q; Y = Q_out; row = g_row; stride = p.qDim;
    } else if (g_row < p.qDim + p.kvDim) {
        W = Wk; S = Sk; S2 = S2k; Y = K_out; row = g_row - p.qDim; stride = p.kvDim;
    } else if (g_row < p.qDim + 2u * p.kvDim) {
        W = Wv; S = Sv; S2 = S2v; Y = V_out; row = g_row - p.qDim - p.kvDim; stride = p.kvDim;
    } else {
        W = Wg; S = Sg; S2 = S2g; Y = G_out; row = g_row - p.qDim - 2u * p.kvDim; stride = p.qDim;
    }

    uint n_toks = min(8u, p.seqLen - t_base);
    uint n_blks = p.cols >> 4u;
    uint x_stride = p.cols >> 2u;
    device const uint2 *w_row = W + ulong(row) * n_blks;
    device const uchar *s_row = S + ulong(row) * n_blks;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint blk = lane; blk < n_blks; blk += 32u) {
        float sc = muse_e4m3_to_f32(s_row[blk]);
        uint2 w2 = w_row[blk];
        uint w0 = w2.x, w1 = w2.y;
        float4 v0 = float4(MUSE_FP4_E2M1[w0 & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 4u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w0 >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 12u) & 0x0Fu]) * sc;
        float4 v1 = float4(MUSE_FP4_E2M1[(w0 >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 20u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w0 >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 28u) & 0x0Fu]) * sc;
        float4 v2 = float4(MUSE_FP4_E2M1[w1 & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 4u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w1 >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 12u) & 0x0Fu]) * sc;
        float4 v3 = float4(MUSE_FP4_E2M1[(w1 >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 20u) & 0x0Fu],
                           MUSE_FP4_E2M1[(w1 >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 28u) & 0x0Fu]) * sc;
        uint b_off = blk << 2u;
        for (uint t = 0u; t < n_toks; ++t) {
            device const float4 *xb = X + ulong(t_base + t) * x_stride + b_off;
            acc[t] += dot(v0, xb[0]) + dot(v1, xb[1]) + dot(v2, xb[2]) + dot(v3, xb[3]);
        }
    }

    float s2 = S2[0];
    for (uint t = 0u; t < n_toks; ++t) {
        float tot = simd_sum(acc[t]) * s2;
        if (lane == 0u) {
            Y[ulong(t_base + t) * stride + row] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. QK Prep: Weightless FP32 QK-RMSNorm + qk_scale_factor + Optional NEOX RoPE
//    + Store K/V into FP16 KV Cache (ring buffer if window > 0, linear if 0).
//    Grid: (heads + kv_heads, T, 1), Threads: (128, 1, 1)
//    tg.x < heads: normalize Q head, scale by qk_scale / sqrt(head_dim), optional RoPE.
//    tg.x >= heads: normalize K head, optional RoPE, write K & V to FP16 KV cache.
// ---------------------------------------------------------------------------
struct MuseQkvPrepParams {
    uint heads;
    uint kvHeads;
    uint headDim;
    uint posBase;
    uint seqLen;
    uint window;      // >0: sliding window ring buffer; 0: full linear cache
    uint cacheSlots;  // window (for sliding) or capacity (for global)
    uint useRope;     // 1 on sliding layers, 0 on global NoPE layers
    float eps;
    float qkScale;    // qk_scale_factor / sqrt(head_dim)
    float ropeBase;
    uint pad0;
};

kernel void muse_qkv_prep(device float *Q [[buffer(0)]],
                          device float *K [[buffer(1)]],
                          device const float *V [[buffer(2)]],
                          device half *K_cache [[buffer(3)]],
                          device half *V_cache [[buffer(4)]],
                          constant MuseQkvPrepParams &p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint h_idx = tg.x;
    uint tok = tg.y;
    if (tok >= p.seqLen || h_idx >= p.heads + p.kvHeads) return;

    uint hd = p.headDim;
    uint half_hd = hd >> 1u;
    uint pos = p.posBase + tok;
    threadgroup float sums[4];

    if (h_idx < p.heads) {
        device float *q = Q + (ulong(tok) * p.heads + h_idx) * hd;
        float sq = 0.0f;
        for (uint i = tid; i < hd; i += 128u) {
            float v = q[i];
            sq += v * v;
        }
        float inv = rsqrt(muse_group_sum128(sq, tid, sums) / float(hd) + p.eps);
        // Apply weightless RMSNorm, then optional NEOX RoPE, then scale Q.
        if (p.useRope != 0u) {
            for (uint i = tid; i < half_hd; i += 128u) {
                float x0 = q[i] * inv;
                float x1 = q[i + half_hd] * inv;
                float freq = pow(p.ropeBase, -float(2u * i) / float(hd));
                float ang = float(pos) * freq;
                float c = cos(ang);
                float s = sin(ang);
                q[i]           = (x0 * c - x1 * s) * p.qkScale;
                q[i + half_hd] = (x0 * s + x1 * c) * p.qkScale;
            }
        } else {
            for (uint i = tid; i < hd; i += 128u) {
                q[i] = q[i] * inv * p.qkScale;
            }
        }
    } else {
        uint kvh = h_idx - p.heads;
        device float *k = K + (ulong(tok) * p.kvHeads + kvh) * hd;
        device const float *v = V + (ulong(tok) * p.kvHeads + kvh) * hd;
        float sq = 0.0f;
        for (uint i = tid; i < hd; i += 128u) {
            float val = k[i];
            sq += val * val;
        }
        float inv = rsqrt(muse_group_sum128(sq, tid, sums) / float(hd) + p.eps);

        uint slot = (p.window > 0u) ? (pos % p.cacheSlots) : pos;
        device half *kc = K_cache + (ulong(kvh) * p.cacheSlots + slot) * hd;
        device half *vc = V_cache + (ulong(kvh) * p.cacheSlots + slot) * hd;

        if (p.useRope != 0u) {
            for (uint i = tid; i < half_hd; i += 128u) {
                float x0 = k[i] * inv;
                float x1 = k[i + half_hd] * inv;
                float freq = pow(p.ropeBase, -float(2u * i) / float(hd));
                float ang = float(pos) * freq;
                float c = cos(ang);
                float s = sin(ang);
                kc[i]           = half(x0 * c - x1 * s);
                kc[i + half_hd] = half(x0 * s + x1 * c);
            }
        } else {
            for (uint i = tid; i < hd; i += 128u) {
                kc[i] = half(k[i] * inv);
            }
        }
        for (uint i = tid; i < hd; i += 128u) {
            vc[i] = half(v[i]);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Causal GQA Attention + Fused Sigmoid Gate (decode T=1 & prefill T>=1)
//    Note: Q is ALREADY pre-scaled by qk_scale_factor / sqrt(head_dim) in muse_qkv_prep.
//    Grid: (heads, T, 1), Threads: (128, 1, 1) — 1 thread per head_dim element (hd=128).
// ---------------------------------------------------------------------------
struct MuseAttnParams {
    uint heads;
    uint kvHeads;
    uint headDim;
    uint posBase;
    uint seqLen;
    uint window;      // >0: sliding window size; 0: full causal
    uint cacheSlots;  // window or capacity
    uint pad0;
};

kernel void muse_attn_gated(device const float *Q [[buffer(0)]],
                            device const float *Gate [[buffer(1)]],
                            device const half *K_cache [[buffer(2)]],
                            device const half *V_cache [[buffer(3)]],
                            device float *Out [[buffer(4)]],
                            constant MuseAttnParams &p [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint head = tg.x;
    uint tok = tg.y;
    if (head >= p.heads || tok >= p.seqLen) return;

    uint hd = p.headDim;
    uint kvh = head / (p.heads / p.kvHeads);
    uint cur_pos = p.posBase + tok;
    uint start_pos = (p.window > 0u && cur_pos + 1u > p.window) ? (cur_pos + 1u - p.window) : 0u;
    uint end_pos = cur_pos + 1u;

    device const float *q = Q + (ulong(tok) * p.heads + head) * hd;
    device const float *g = Gate + (ulong(tok) * p.heads + head) * hd;
    device float *o = Out + (ulong(tok) * p.heads + head) * hd;
    device const half *kc_base = K_cache + ulong(kvh) * p.cacheSlots * hd;
    device const half *vc_base = V_cache + ulong(kvh) * p.cacheSlots * hd;

    float q_val = (tid < hd) ? q[tid] : 0.0f;
    threadgroup float sums[4];

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint pos = start_pos; pos < end_pos; ++pos) {
        uint slot = (p.window > 0u) ? (pos % p.cacheSlots) : pos;
        device const half *kc = kc_base + ulong(slot) * hd;
        device const half *vc = vc_base + ulong(slot) * hd;

        float prod = (tid < hd) ? (q_val * float(kc[tid])) : 0.0f;
        float score = muse_group_sum128(prod, tid, sums);

        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float beta = exp(score - m_new);
        l = l * alpha + beta;
        float v_val = (tid < hd) ? float(vc[tid]) : 0.0f;
        acc = acc * alpha + beta * v_val;
        m = m_new;
    }

    if (tid < hd) {
        float attn_out = (l > 0.0f) ? (acc / l) : 0.0f;
        float gate_val = 1.0f / (1.0f + exp(-g[tid]));
        o[tid] = attn_out * gate_val;
    }
}

// ---------------------------------------------------------------------------
// 7. SwiGLU: out[i] = silu(gate[i]) * up[i]
//    Grid: (ceildiv(count, 128), 1, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct MuseSwiGluParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void muse_swiglu(device const float *gate [[buffer(0)]],
                        device const float *up [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant MuseSwiGluParams &p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) return;
    float g = gate[gid];
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = silu_g * up[gid];
}

// ---------------------------------------------------------------------------
// 8. Final Logit Scaling + Softcapping:
//      logits[i] = cap * tanh((logits[i] * output_multiplier) / cap)
//    Grid: (ceildiv(vocab, 128), 1, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct MuseLogitCapParams {
    uint vocab;
    float outputMultiplier;
    float softcap;
    uint pad0;
};

kernel void muse_logit_scale_softcap(device float *logits [[buffer(0)]],
                                     constant MuseLogitCapParams &p [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.vocab) return;
    float v = logits[gid] * p.outputMultiplier;
    if (p.softcap > 0.0f) {
        v = p.softcap * tanh(v / p.softcap);
    }
    logits[gid] = v;
}

// ---------------------------------------------------------------------------
// 9. On-GPU Greedy Argmax (supports single token or batched verify B tokens!)
//    Grid: (seqLen, 1, 1), Threads: (256, 1, 1)
// ---------------------------------------------------------------------------
struct MuseArgmaxParams {
    uint vocab;
    uint seqLen;
    uint pad1;
    uint pad2;
};

kernel void muse_argmax(device const float *logits [[buffer(0)]],
                        device uint *token_out [[buffer(1)]],
                        constant MuseArgmaxParams &p [[buffer(2)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= p.seqLen) return;
    device const float *row = logits + ulong(tg) * p.vocab;
    threadgroup float sh_val[256];
    threadgroup uint sh_idx[256];
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < p.vocab; i += 256u) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    sh_val[tid] = best_v;
    sh_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = sh_val[tid + s];
            uint oi = sh_idx[tid + s];
            if (ov > sh_val[tid] || (ov == sh_val[tid] && oi < sh_idx[tid])) {
                sh_val[tid] = ov;
                sh_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        token_out[tg] = sh_idx[0];
    }
}

// ---------------------------------------------------------------------------
// 9b. DFlash-2 Target Layer Hidden-State Tap Copy
//     dst[(r * nTaps + tapIdx) * hidden + c] = src[r * hidden + c]
//     Grid: (ceildiv(seqLen * hidden, 256), 1, 1), Threads: (256, 1, 1)
// ---------------------------------------------------------------------------
struct MuseTapParams {
    uint seqLen;
    uint hidden;
    uint nTaps;
    uint tapIdx;
};

kernel void muse_tap_copy(device const float *src [[buffer(0)]],
                          device float *dst [[buffer(1)]],
                          constant MuseTapParams &p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    uint total = p.seqLen * p.hidden;
    if (gid >= total) return;
    uint r = gid / p.hidden;
    uint c = gid % p.hidden;
    dst[(ulong(r) * p.nTaps + p.tapIdx) * p.hidden + c] = src[gid];
}

// ---------------------------------------------------------------------------
// 10. Hardware simdgroup_half8x8 NVFP4 GEMM (BM=64, BN=16, BK=32)
//     All 128 threads unpack 1 NVFP4 block each (64 rows x 2 blocks = 128 blocks).
//     Each of 4 SIMD groups computes a 16x16 tile (4 simdgroup_float8x8 accs).
//     Grid: (ceildiv(rows, 64), ceildiv(seqLen, 16), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_gemm_sg_nvfp4(device const uint2 *W [[buffer(0)]],
                               device const uchar *S [[buffer(1)]],
                               device const float *S2 [[buffer(2)]],
                               device const float *X [[buffer(3)]],
                               device float *Y [[buffer(4)]],
                               constant MuseMatvecParams &p [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint row_base = tg.x * 64u;
    uint t_base = tg.y * 16u;
    if (row_base >= p.rows || t_base >= p.seqLen) return;

    uint sg = tid >> 5u;
    uint n_blks = p.cols >> 4u;

    threadgroup half W_tile[64][32];
    threadgroup half X_tile[32][16];
    threadgroup float C_tile[64][16];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint lr_w = tid >> 1u;
    uint lb_w = tid & 1u;
    uint r_w = row_base + lr_w;
    uint c_off = lb_w << 4u;

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        // 1. All 128 threads unpack 1 NVFP4 block each (64 rows x 32 cols)
        uint blk = (k0 >> 4u) + lb_w;
        threadgroup half4 *w_dst = reinterpret_cast<threadgroup half4 *>(&W_tile[lr_w][c_off]);
        if (r_w < p.rows && blk < n_blks) {
            float sc = muse_e4m3_to_f32(S[ulong(r_w) * n_blks + blk]);
            uint2 w2 = W[ulong(r_w) * n_blks + blk];
            uint w0 = w2.x, w1 = w2.y;
            w_dst[0] = half4(float4(MUSE_FP4_E2M1[w0 & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 4u) & 0x0Fu],
                                    MUSE_FP4_E2M1[(w0 >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 12u) & 0x0Fu]) * sc);
            w_dst[1] = half4(float4(MUSE_FP4_E2M1[(w0 >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 20u) & 0x0Fu],
                                    MUSE_FP4_E2M1[(w0 >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(w0 >> 28u) & 0x0Fu]) * sc);
            w_dst[2] = half4(float4(MUSE_FP4_E2M1[w1 & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 4u) & 0x0Fu],
                                    MUSE_FP4_E2M1[(w1 >> 8u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 12u) & 0x0Fu]) * sc);
            w_dst[3] = half4(float4(MUSE_FP4_E2M1[(w1 >> 16u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 20u) & 0x0Fu],
                                    MUSE_FP4_E2M1[(w1 >> 24u) & 0x0Fu], MUSE_FP4_E2M1[(w1 >> 28u) & 0x0Fu]) * sc);
        } else {
            w_dst[0] = half4(0.0f); w_dst[1] = half4(0.0f);
            w_dst[2] = half4(0.0f); w_dst[3] = half4(0.0f);
        }

        // 2. Load X_tile[32][16] (512 elems across 128 threads = 4 elems/thread)
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lk = idx >> 4u;
            uint lt = idx & 15u;
            uint tok = t_base + lt;
            uint col = k0 + lk;
            X_tile[lk][lt] = (tok < p.seqLen && col < p.cols)
                ? half(X[ulong(tok) * p.cols + col])
                : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8x8 simdgroup MMA (4 K-steps, 16x16 per simdgroup)
        uint sg_row = sg * 16u;
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &W_tile[sg_row][ks], 32);
            simdgroup_load(a1, &W_tile[sg_row + 8u][ks], 32);
            simdgroup_load(b0, &X_tile[ks][0], 16);
            simdgroup_load(b1, &X_tile[ks][8], 16);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_row = sg * 16u;
    simdgroup_store(acc00, &C_tile[sg_row][0], 16);
    simdgroup_store(acc01, &C_tile[sg_row][8], 16);
    simdgroup_store(acc10, &C_tile[sg_row + 8u][0], 16);
    simdgroup_store(acc11, &C_tile[sg_row + 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s2 = S2[0];
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint lr = idx >> 4u;
        uint lt = idx & 15u;
        uint r = row_base + lr;
        uint tok = t_base + lt;
        if (r < p.rows && tok < p.seqLen) {
            Y[ulong(tok) * p.dstStride + r] = C_tile[lr][lt] * s2;
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Hardware simdgroup_half8x8 Fused MLP Gate + Up + SwiGLU GEMM (BM=32, BN=16, BK=32)
//     Grid: (ceildiv(rows, 32), ceildiv(seqLen, 16), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_mlp_gate_up_swiglu_sg_nvfp4(device const uint2 *Wg [[buffer(0)]],
                                             device const uchar *Sg [[buffer(1)]],
                                             device const float *S2g [[buffer(2)]],
                                             device const uint2 *Wu [[buffer(3)]],
                                             device const uchar *Su [[buffer(4)]],
                                             device const float *S2u [[buffer(5)]],
                                             device const float *X [[buffer(6)]],
                                             device float *Y [[buffer(7)]],
                                             constant MuseMatvecParams &p [[buffer(8)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    uint row_base = tg.x * 32u;
    uint t_base = tg.y * 16u;
    if (row_base >= p.rows || t_base >= p.seqLen) return;

    uint sg = tid >> 5u;
    uint n_blks = p.cols >> 4u;

    threadgroup half Wg_tile[32][32];
    threadgroup half Wu_tile[32][32];
    threadgroup half X_tile[32][16];
    threadgroup float G_tile[32][16];
    threadgroup float U_tile[32][16];

    simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        if (tid < 64u) {
            uint lr = tid >> 1u;
            uint lb = tid & 1u;
            uint r = row_base + lr;
            uint blk = (k0 >> 4u) + lb;
            uint c_off = lb << 4u;
            if (r < p.rows && blk < n_blks) {
                float scg = muse_e4m3_to_f32(Sg[ulong(r) * n_blks + blk]);
                uint2 w2 = Wg[ulong(r) * n_blks + blk];
                uint w0 = w2.x, w1 = w2.y;
                Wg_tile[lr][c_off + 0u]  = half(MUSE_FP4_E2M1[w0 & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 1u]  = half(MUSE_FP4_E2M1[(w0 >> 4u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 2u]  = half(MUSE_FP4_E2M1[(w0 >> 8u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 3u]  = half(MUSE_FP4_E2M1[(w0 >> 12u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 4u]  = half(MUSE_FP4_E2M1[(w0 >> 16u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 5u]  = half(MUSE_FP4_E2M1[(w0 >> 20u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 6u]  = half(MUSE_FP4_E2M1[(w0 >> 24u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 7u]  = half(MUSE_FP4_E2M1[(w0 >> 28u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 8u]  = half(MUSE_FP4_E2M1[w1 & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 9u]  = half(MUSE_FP4_E2M1[(w1 >> 4u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 10u] = half(MUSE_FP4_E2M1[(w1 >> 8u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 11u] = half(MUSE_FP4_E2M1[(w1 >> 12u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 12u] = half(MUSE_FP4_E2M1[(w1 >> 16u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 13u] = half(MUSE_FP4_E2M1[(w1 >> 20u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 14u] = half(MUSE_FP4_E2M1[(w1 >> 24u) & 0x0Fu] * scg);
                Wg_tile[lr][c_off + 15u] = half(MUSE_FP4_E2M1[(w1 >> 28u) & 0x0Fu] * scg);
            } else {
                for (uint j = 0u; j < 16u; ++j) Wg_tile[lr][c_off + j] = half(0.0f);
            }
        } else {
            uint u_tid = tid - 64u;
            uint lr = u_tid >> 1u;
            uint lb = u_tid & 1u;
            uint r = row_base + lr;
            uint blk = (k0 >> 4u) + lb;
            uint c_off = lb << 4u;
            if (r < p.rows && blk < n_blks) {
                float scu = muse_e4m3_to_f32(Su[ulong(r) * n_blks + blk]);
                uint2 w2 = Wu[ulong(r) * n_blks + blk];
                uint w0 = w2.x, w1 = w2.y;
                Wu_tile[lr][c_off + 0u]  = half(MUSE_FP4_E2M1[w0 & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 1u]  = half(MUSE_FP4_E2M1[(w0 >> 4u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 2u]  = half(MUSE_FP4_E2M1[(w0 >> 8u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 3u]  = half(MUSE_FP4_E2M1[(w0 >> 12u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 4u]  = half(MUSE_FP4_E2M1[(w0 >> 16u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 5u]  = half(MUSE_FP4_E2M1[(w0 >> 20u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 6u]  = half(MUSE_FP4_E2M1[(w0 >> 24u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 7u]  = half(MUSE_FP4_E2M1[(w0 >> 28u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 8u]  = half(MUSE_FP4_E2M1[w1 & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 9u]  = half(MUSE_FP4_E2M1[(w1 >> 4u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 10u] = half(MUSE_FP4_E2M1[(w1 >> 8u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 11u] = half(MUSE_FP4_E2M1[(w1 >> 12u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 12u] = half(MUSE_FP4_E2M1[(w1 >> 16u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 13u] = half(MUSE_FP4_E2M1[(w1 >> 20u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 14u] = half(MUSE_FP4_E2M1[(w1 >> 24u) & 0x0Fu] * scu);
                Wu_tile[lr][c_off + 15u] = half(MUSE_FP4_E2M1[(w1 >> 28u) & 0x0Fu] * scu);
            } else {
                for (uint j = 0u; j < 16u; ++j) Wu_tile[lr][c_off + j] = half(0.0f);
            }
        }
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lk = idx >> 4u;
            uint lt = idx & 15u;
            uint tok = t_base + lt;
            uint col = k0 + lk;
            X_tile[lk][lt] = (tok < p.seqLen && col < p.cols)
                ? half(X[ulong(tok) * p.cols + col])
                : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 ag, au, b0, b1;
            simdgroup_load(ag, &Wg_tile[sg * 8u][ks], 32);
            simdgroup_load(au, &Wu_tile[sg * 8u][ks], 32);
            simdgroup_load(b0, &X_tile[ks][0], 16);
            simdgroup_load(b1, &X_tile[ks][8], 16);
            simdgroup_multiply_accumulate(g0, ag, b0, g0);
            simdgroup_multiply_accumulate(g1, ag, b1, g1);
            simdgroup_multiply_accumulate(u0, au, b0, u0);
            simdgroup_multiply_accumulate(u1, au, b1, u1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(g0, &G_tile[sg * 8u][0], 16);
    simdgroup_store(g1, &G_tile[sg * 8u][8], 16);
    simdgroup_store(u0, &U_tile[sg * 8u][0], 16);
    simdgroup_store(u1, &U_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s2g = S2g[0], s2u = S2u[0];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lr = idx >> 4u;
        uint lt = idx & 15u;
        uint r = row_base + lr;
        uint tok = t_base + lt;
        if (r < p.rows && tok < p.seqLen) {
            float g = G_tile[lr][lt] * s2g;
            float u = U_tile[lr][lt] * s2u;
            Y[ulong(tok) * p.dstStride + r] = (g / (1.0f + exp(-g))) * u;
        }
    }
}
