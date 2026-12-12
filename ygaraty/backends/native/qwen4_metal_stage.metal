// Unified Native Apple Silicon Metal shaders for Qwen4-35B-A3B.
// Includes:
//   - All 8 dense GEMV kinds (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, BF16, F32) with simd_sum()
//   - All 8 routed MoE kinds (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, Q4_K) + moe_topk
//   - RMSNorm, SwiGLU, Hyper-Connection elementwise ops, PLE gate+conv
//   - Gated DeltaNet (conv1d + recurrent delta rule)
//   - Partial RoPE + Group-32 Q8_0 KV store + dense/QSA sparse attention + argmax
#include "qwen4_metal_moe.metal"

constant int8_t IQ4_NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct GemvParams {
    uint32_t rows;
    uint32_t cols;
    uint32_t rowBytes;
    uint32_t tokens;
    uint32_t rowOffset; // starting row offset in W (e.g. for split down/inject)
    uint32_t yStride;   // output stride per token (0 = rows)
    uint32_t pad0;
    uint32_t pad1;
};

#define GEMV_Y_OUT(t, row) y[uint64_t(t) * (p.yStride ? p.yStride : p.rows) + (row)]

kernel void gemv_IQ4_XS(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *xt = x + uint64_t(t) * p.cols;
    uint nSub = p.cols >> 5u;
    float acc = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        uint sb = it >> 3u;
        uint sub = it & 7u;
        const device uchar *b = wr + sb * 136u;
        float d = float(load_half(b));
        uint hi = uint(b[2]) | (uint(b[3]) << 8);
        uint sc = ((b[4 + (sub >> 1)] >> ((sub & 1u) * 4u)) & 15u) | (((hi >> (sub * 2u)) & 3u) << 4u);
        float scale = d * (float(sc) - 32.0f);
        const device uchar *qs = b + 8 + sub * 16u;
        const device float *xs = xt + it * 32u;
        float sAcc = 0.0f;
        for (uint i = 0; i < 16u; i += 4u) {
            uint q0 = qs[i], q1 = qs[i + 1u], q2 = qs[i + 2u], q3 = qs[i + 3u];
            float4 lo = float4(IQ4_NL_LUT[q0 & 15u], IQ4_NL_LUT[q1 & 15u], IQ4_NL_LUT[q2 & 15u], IQ4_NL_LUT[q3 & 15u]);
            float4 h4 = float4(IQ4_NL_LUT[q0 >> 4u], IQ4_NL_LUT[q1 >> 4u], IQ4_NL_LUT[q2 >> 4u], IQ4_NL_LUT[q3 >> 4u]);
            sAcc += dot(lo, *(const device float4 *)(xs + i)) + dot(h4, *(const device float4 *)(xs + 16u + i));
        }
        acc += scale * sAcc;
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

kernel void gemv_Q4_K(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (p.pad0 == 4u && p.tokens == 1u && p.cols <= 5120u && (p.cols & 255u) == 0u) {
        (void)tid;
        const device float4 *gx4 = reinterpret_cast<const device float4 *>(x);
        uint row0 = tg.x * 16u + sg * 4u;
        if (row0 >= p.rows) return;
        uint k_blocks = p.cols >> 8u;
        uint lane8 = lane & 7u;
        float4 acc = float4(0.0f);
        uint r1 = min(row0 + 1u, p.rows - 1u);
        uint r2 = min(row0 + 2u, p.rows - 1u);
        uint r3 = min(row0 + 3u, p.rows - 1u);
        const device uchar *wr0 = W + uint64_t(row0 + p.rowOffset) * p.rowBytes;
        const device uchar *wr1 = W + uint64_t(r1 + p.rowOffset) * p.rowBytes;
        const device uchar *wr2 = W + uint64_t(r2 + p.rowOffset) * p.rowBytes;
        const device uchar *wr3 = W + uint64_t(r3 + p.rowOffset) * p.rowBytes;
        const device uchar *wrs[4] = {wr0, wr1, wr2, wr3};
        for (uint k = lane >> 3u; k < k_blocks; k += 4u) {
            #pragma clang loop unroll(full)
            for (uint pr = 0; pr < 4u; ++pr) {
                uint j0 = 2u * pr, j1 = j0 + 1u;
                float4 v0 = gx4[64u * k + 8u * j0 + lane8], v1 = gx4[64u * k + 8u * j1 + lane8];
                float xs0 = v0.x + v0.y + v0.z + v0.w, xs1 = v1.x + v1.y + v1.z + v1.w;
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 4u; ++r) {
                    const device uchar *b = wrs[r] + k * 144u;
                    float d0 = float(load_half(b)), d1 = float(load_half(b + 2));
                    const device uchar *s = b + 4;
                    uint sc0 = j0 < 4u ? (s[j0] & 63u) : ((s[j0 + 4u] & 15u) | ((s[j0 - 4u] >> 6u) << 4u));
                    uint mn0 = j0 < 4u ? (s[j0 + 4u] & 63u) : ((s[j0 + 4u] >> 4u) | ((s[j0] >> 6u) << 4u));
                    uint sc1 = j1 < 4u ? (s[j1] & 63u) : ((s[j1 + 4u] & 15u) | ((s[j1 - 4u] >> 6u) << 4u));
                    uint mn1 = j1 < 4u ? (s[j1 + 4u] & 63u) : ((s[j1 + 4u] >> 4u) | ((s[j1] >> 6u) << 4u));
                    uchar4 q = *reinterpret_cast<const device packed_uchar4 *>(b + 16u + 32u * pr + 4u * lane8);
                    acc[r] += (d0 * float(sc0)) * dot(float4(q & 15u), v0) - (d1 * float(mn0)) * xs0;
                    acc[r] += (d0 * float(sc1)) * dot(float4(q >> 4u), v1) - (d1 * float(mn1)) * xs1;
                }
            }
        }
        float4 tot = simd_sum(acc);
        if (lane == 0u) {
            for (uint r = 0; r < 4u && row0 + r < p.rows; ++r) y[row0 + r] = tot[r];
        }
        return;
    }
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *xt = x + uint64_t(t) * p.cols;
    if (p.cols >= 4096u && (p.cols & 1023u) == 0u) {
        uint k_blocks = p.cols >> 8u;
        uint lane8 = lane & 7u;
        const device float4 *x4 = reinterpret_cast<const device float4 *>(xt);
        float acc = 0.0f;
        for (uint k = lane >> 3u; k < k_blocks; k += 4u) {
            const device uchar *b = wr + k * 144u;
            float d0 = float(load_half(b)), d1 = float(load_half(b + 2));
            const device uchar *s = b + 4;
            for (uint pr = 0; pr < 4u; ++pr) {
                uint j0 = 2u * pr, j1 = j0 + 1u;
                uint sc0 = j0 < 4u ? (s[j0] & 63u) : ((s[j0 + 4u] & 15u) | ((s[j0 - 4u] >> 6u) << 4u));
                uint mn0 = j0 < 4u ? (s[j0 + 4u] & 63u) : ((s[j0 + 4u] >> 4u) | ((s[j0] >> 6u) << 4u));
                uint sc1 = j1 < 4u ? (s[j1] & 63u) : ((s[j1 + 4u] & 15u) | ((s[j1 - 4u] >> 6u) << 4u));
                uint mn1 = j1 < 4u ? (s[j1 + 4u] & 63u) : ((s[j1 + 4u] >> 4u) | ((s[j1] >> 6u) << 4u));
                uchar4 q = *reinterpret_cast<const device packed_uchar4 *>(b + 16u + 32u * pr + 4u * lane8);
                float4 v0 = x4[64u * k + 8u * j0 + lane8], v1 = x4[64u * k + 8u * j1 + lane8];
                acc += (d0 * float(sc0)) * dot(float4(q & 15u), v0) - (d1 * float(mn0)) * (v0.x + v0.y + v0.z + v0.w);
                acc += (d0 * float(sc1)) * dot(float4(q >> 4u), v1) - (d1 * float(mn1)) * (v1.x + v1.y + v1.z + v1.w);
            }
        }
        float sum = simd_sum(acc);
        if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
        return;
    }
    uint nSub = p.cols >> 5u;
    float acc = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        acc += dot_sub_Q4_K(wr + (it >> 3u) * 144u, it & 7u, xt + it * 32u);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

kernel void gemv_Q5_K(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *xt = x + uint64_t(t) * p.cols;
    uint nSub = p.cols >> 5u;
    float acc = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        uint sb = it >> 3u;
        uint sub = it & 7u;
        const device uchar *b = wr + sb * 176u;
        float d = float(load_half(b));
        float dm = float(load_half(b + 2));
        const device uchar *sc = b + 4;
        uint s_i, m_i;
        if (sub < 4u) {
            s_i = sc[sub] & 63u;
            m_i = sc[sub + 4] & 63u;
        } else {
            uint k = sub - 4u;
            s_i = (sc[k + 8] & 15u) | ((sc[k] >> 6u) << 4u);
            m_i = (sc[k + 8] >> 4u) | ((sc[k + 4] >> 6u) << 4u);
        }
        float ds = d * float(s_i);
        float dmin = dm * float(m_i);
        const device uchar *qh = b + 16;
        const device uchar *qs = b + 48 + (sub >> 1u) * 32u;
        uint shift = (sub & 1u) * 4u;
        const device float *xs = xt + it * 32u;
        float sAcc = 0.0f, xsum = 0.0f;
        for (uint i = 0; i < 32u; i += 4u) {
            float4 qv = float4(
                float(((qs[i] >> shift) & 15u) | (((qh[i] >> sub) & 1u) << 4u)),
                float(((qs[i+1] >> shift) & 15u) | (((qh[i+1] >> sub) & 1u) << 4u)),
                float(((qs[i+2] >> shift) & 15u) | (((qh[i+2] >> sub) & 1u) << 4u)),
                float(((qs[i+3] >> shift) & 15u) | (((qh[i+3] >> sub) & 1u) << 4u))
            );
            float4 xv = *(const device float4 *)(xs + i);
            sAcc += dot(qv, xv);
            xsum += xv.x + xv.y + xv.z + xv.w;
        }
        acc += ds * sAcc - dmin * xsum;
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

kernel void gemv_Q6_K(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (p.pad0 == 4u && p.tokens == 1u && p.cols <= 5120u && (p.cols & 255u) == 0u) {
        (void)tid;
        const device float4 *gx4 = reinterpret_cast<const device float4 *>(x);
        uint row0 = tg.x * 16u + sg * 4u;
        if (row0 >= p.rows) return;
        uint k_blocks = p.cols >> 8u;
        uint lane8 = lane & 7u;
        float4 acc = float4(0.0f);
        uint r1 = min(row0 + 1u, p.rows - 1u);
        uint r2 = min(row0 + 2u, p.rows - 1u);
        uint r3 = min(row0 + 3u, p.rows - 1u);
        const device uchar *wrs[4] = {
            W + uint64_t(row0 + p.rowOffset) * p.rowBytes,
            W + uint64_t(r1 + p.rowOffset) * p.rowBytes,
            W + uint64_t(r2 + p.rowOffset) * p.rowBytes,
            W + uint64_t(r3 + p.rowOffset) * p.rowBytes
        };
        for (uint k = lane >> 3u; k < k_blocks; k += 4u) {
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2u; ++h) {
                #pragma clang loop unroll(full)
                for (uint c = 0; c < 2u; ++c) {
                    float4 vx0 = gx4[64u * k + 32u * h + 8u * c + lane8];
                    float4 vx1 = gx4[64u * k + 32u * h + 8u * c + 16u + lane8];
                    uint g = 8u * h + 2u * c + (lane8 >> 2u);
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < 4u; ++r) {
                        const device uchar *b = wrs[r] + k * 210u;
                        float scale = float(load_half(b + 208));
                        const device int8_t *s = reinterpret_cast<const device int8_t *>(b + 192);
                        uchar4 hi = *reinterpret_cast<const device packed_uchar4 *>(b + 128u + 32u * h + 4u * lane8);
                        uchar4 lo = *reinterpret_cast<const device packed_uchar4 *>(b + 64u * h + 32u * c + 4u * lane8);
                        float4 a = float4((lo & 15u) | (((hi >> (2u * c)) & 3u) << 4u)) - 32.0f;
                        float4 z = float4((lo >> 4u) | (((hi >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
                        acc[r] += scale * (float(s[g]) * dot(a, vx0) + float(s[g + 4u]) * dot(z, vx1));
                    }
                }
            }
        }
        float4 tot = simd_sum(acc);
        if (lane == 0u) {
            for (uint r = 0; r < 4u && row0 + r < p.rows; ++r) y[row0 + r] = tot[r];
        }
        return;
    }
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *xt = x + uint64_t(t) * p.cols;
    if (p.cols >= 4096u && (p.cols & 1023u) == 0u) {
        uint k_blocks = p.cols >> 8u;
        uint lane8 = lane & 7u;
        const device float4 *x4 = reinterpret_cast<const device float4 *>(xt);
        float acc = 0.0f;
        for (uint k = lane >> 3u; k < k_blocks; k += 4u) {
            const device uchar *b = wr + k * 210u;
            float scale = float(load_half(b + 208));
            const device int8_t *s = reinterpret_cast<const device int8_t *>(b + 192);
            float sum = 0.0f;
            for (uint h = 0; h < 2u; ++h) {
                uchar4 hi = *reinterpret_cast<const device packed_uchar4 *>(b + 128u + 32u * h + 4u * lane8);
                for (uint c = 0; c < 2u; ++c) {
                    uchar4 lo = *reinterpret_cast<const device packed_uchar4 *>(b + 64u * h + 32u * c + 4u * lane8);
                    float4 a = float4((lo & 15u) | (((hi >> (2u * c)) & 3u) << 4u)) - 32.0f;
                    float4 z = float4((lo >> 4u) | (((hi >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
                    uint g = 8u * h + 2u * c + (lane8 >> 2u);
                    sum += float(s[g]) * dot(a, x4[64u * k + 32u * h + 8u * c + lane8])
                         + float(s[g + 4u]) * dot(z, x4[64u * k + 32u * h + 8u * c + 16u + lane8]);
                }
            }
            acc += scale * sum;
        }
        float total = simd_sum(acc);
        if (lane == 0u) GEMV_Y_OUT(t, row) = total;
        return;
    }
    uint nSub = p.cols >> 5u;
    float acc = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        uint sb = it >> 3u;
        uint sub = it & 7u;
        const device uchar *b = wr + sb * 210u;
        float d = float(load_half(b + 208));
        uint n = sub >> 2u;
        uint r = sub & 3u;
        const device uchar *ql = b + n * 64u + (r & 1u) * 32u;
        const device uchar *qh = b + 128u + n * 32u;
        const device int8_t *sc = (const device int8_t *)(b + 192u + n * 8u + r * 2u);
        uint qlShift = (r >> 1u) * 4u;
        uint qhShift = r * 2u;
        const device float *xs = xt + it * 32u;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint l = 0; l < 16u; l += 4u) {
            float4 qv0 = float4(
                float(int(((ql[l] >> qlShift) & 15u) | (((qh[l] >> qhShift) & 3u) << 4u)) - 32),
                float(int(((ql[l+1] >> qlShift) & 15u) | (((qh[l+1] >> qhShift) & 3u) << 4u)) - 32),
                float(int(((ql[l+2] >> qlShift) & 15u) | (((qh[l+2] >> qhShift) & 3u) << 4u)) - 32),
                float(int(((ql[l+3] >> qlShift) & 15u) | (((qh[l+3] >> qhShift) & 3u) << 4u)) - 32)
            );
            float4 qv1 = float4(
                float(int(((ql[l+16] >> qlShift) & 15u) | (((qh[l+16] >> qhShift) & 3u) << 4u)) - 32),
                float(int(((ql[l+17] >> qlShift) & 15u) | (((qh[l+17] >> qhShift) & 3u) << 4u)) - 32),
                float(int(((ql[l+18] >> qlShift) & 15u) | (((qh[l+18] >> qhShift) & 3u) << 4u)) - 32),
                float(int(((ql[l+19] >> qlShift) & 15u) | (((qh[l+19] >> qhShift) & 3u) << 4u)) - 32)
            );
            s0 += dot(qv0, *(const device float4 *)(xs + l));
            s1 += dot(qv1, *(const device float4 *)(xs + 16u + l));
        }
        acc += d * (float(sc[0]) * s0 + float(sc[1]) * s1);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

kernel void gemv_Q8_0(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *xt = x + uint64_t(t) * p.cols;
    uint nBlk = p.cols >> 5u;
    float acc = 0.0f;
    for (uint b = lane; b < nBlk; b += 32u) {
        const device uchar *bp = wr + b * 34u;
        float d = float(load_half(bp));
        const device int8_t *qs = (const device int8_t *)(bp + 2);
        const device float *xs = xt + b * 32u;
        float sAcc = 0.0f;
        for (uint i = 0; i < 32u; i += 4u) {
            float4 qv = float4(qs[i], qs[i + 1u], qs[i + 2u], qs[i + 3u]);
            sAcc += dot(qv, *(const device float4 *)(xs + i));
        }
        acc += d * sAcc;
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

kernel void gemv_Q4_0(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *xt = x + uint64_t(t) * p.cols;
    uint nBlk = p.cols >> 5u;
    float acc = 0.0f;
    for (uint b = lane; b < nBlk; b += 32u) {
        const device uchar *bp = wr + b * 18u;
        float d = float(load_half(bp));
        const device uchar *qs = bp + 2;
        const device float *xs = xt + b * 32u;
        float sAcc = 0.0f;
        for (uint i = 0; i < 16u; i += 4u) {
            uint q0 = qs[i], q1 = qs[i + 1u], q2 = qs[i + 2u], q3 = qs[i + 3u];
            float4 lo = float4(int(q0 & 15u) - 8, int(q1 & 15u) - 8, int(q2 & 15u) - 8, int(q3 & 15u) - 8);
            float4 hi = float4(int(q0 >> 4u) - 8, int(q1 >> 4u) - 8, int(q2 >> 4u) - 8, int(q3 >> 4u) - 8);
            sAcc += dot(lo, *(const device float4 *)(xs + i)) + dot(hi, *(const device float4 *)(xs + 16u + i));
        }
        acc += d * sAcc;
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

kernel void gemv_BF16(
    const device uint16_t *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device uint16_t *wr = W + uint64_t(row + p.rowOffset) * p.cols;
    const device float *xt = x + uint64_t(t) * p.cols;
    float acc = 0.0f;
    for (uint c = lane * 4u; c < p.cols; c += 128u) {
        float4 wv = float4(
            as_type<float>(uint32_t(wr[c]) << 16),
            as_type<float>(uint32_t(wr[c + 1u]) << 16),
            as_type<float>(uint32_t(wr[c + 2u]) << 16),
            as_type<float>(uint32_t(wr[c + 3u]) << 16)
        );
        acc += dot(wv, *(const device float4 *)(xt + c));
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

kernel void gemv_F32(
    const device float *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t = tg.y;
    const device float *wr = W + uint64_t(row + p.rowOffset) * p.cols;
    const device float *xt = x + uint64_t(t) * p.cols;
    float acc = 0.0f;
    for (uint c = lane * 4u; c < p.cols; c += 128u) {
        acc += dot(*(const device float4 *)(wr + c), *(const device float4 *)(xt + c));
    }
    float sum = simd_sum(acc);
    if (lane == 0u) GEMV_Y_OUT(t, row) = sum;
}

// Specialized 2-token and 4-token weight-reuse kernels (scalar registers, zero array spill)
kernel void gemv_Q8_0_2(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *x0 = x;
    const device float *x1 = x + p.cols;
    uint nBlk = p.cols >> 5u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint b = lane; b < nBlk; b += 32u) {
        const device uchar *bp = wr + b * 34u;
        float d = float(load_half(bp));
        const device int8_t *qs = (const device int8_t *)(bp + 2);
        const device float *xs0 = x0 + b * 32u;
        const device float *xs1 = x1 + b * 32u;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint i = 0; i < 32u; i += 4u) {
            float4 qv = float4(qs[i], qs[i + 1u], qs[i + 2u], qs[i + 3u]);
            s0 += dot(qv, *(const device float4 *)(xs0 + i));
            s1 += dot(qv, *(const device float4 *)(xs1 + i));
        }
        acc0 += d * s0; acc1 += d * s1;
    }
    float sum0 = simd_sum(acc0), sum1 = simd_sum(acc1);
    if (lane == 0u) { GEMV_Y_OUT(0u, row) = sum0; GEMV_Y_OUT(1u, row) = sum1; }
}

kernel void gemv_IQ4_XS_4(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t0 = tg.y * 4u;
    uint t1 = min(t0 + 1u, p.tokens - 1u);
    uint t2 = min(t0 + 2u, p.tokens - 1u);
    uint t3 = min(t0 + 3u, p.tokens - 1u);
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *x0 = x + uint64_t(t0) * p.cols;
    const device float *x1 = x + uint64_t(t1) * p.cols;
    const device float *x2 = x + uint64_t(t2) * p.cols;
    const device float *x3 = x + uint64_t(t3) * p.cols;
    uint nSub = p.cols >> 5u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        uint sb = it >> 3u;
        uint sub = it & 7u;
        const device uchar *b = wr + sb * 136u;
        float d = float(load_half(b));
        uint hi = uint(b[2]) | (uint(b[3]) << 8);
        uint sc = ((b[4 + (sub >> 1)] >> ((sub & 1u) * 4u)) & 15u) | (((hi >> (sub * 2u)) & 3u) << 4u);
        float scale = d * (float(sc) - 32.0f);
        const device uchar *qs = b + 8 + sub * 16u;
        uint o = it * 32u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint i = 0; i < 16u; i += 4u) {
            uint q0 = qs[i], q1 = qs[i + 1u], q2 = qs[i + 2u], q3 = qs[i + 3u];
            float4 lo = float4(IQ4_NL_LUT[q0 & 15u], IQ4_NL_LUT[q1 & 15u], IQ4_NL_LUT[q2 & 15u], IQ4_NL_LUT[q3 & 15u]);
            float4 h4 = float4(IQ4_NL_LUT[q0 >> 4u], IQ4_NL_LUT[q1 >> 4u], IQ4_NL_LUT[q2 >> 4u], IQ4_NL_LUT[q3 >> 4u]);
            s0 += dot(lo, *(const device float4 *)(x0 + o + i)) + dot(h4, *(const device float4 *)(x0 + o + 16u + i));
            s1 += dot(lo, *(const device float4 *)(x1 + o + i)) + dot(h4, *(const device float4 *)(x1 + o + 16u + i));
            s2 += dot(lo, *(const device float4 *)(x2 + o + i)) + dot(h4, *(const device float4 *)(x2 + o + 16u + i));
            s3 += dot(lo, *(const device float4 *)(x3 + o + i)) + dot(h4, *(const device float4 *)(x3 + o + 16u + i));
        }
        acc0 += scale * s0; acc1 += scale * s1; acc2 += scale * s2; acc3 += scale * s3;
    }
    float sum0 = simd_sum(acc0), sum1 = simd_sum(acc1), sum2 = simd_sum(acc2), sum3 = simd_sum(acc3);
    if (lane == 0u) {
        GEMV_Y_OUT(t0, row) = sum0;
        if (t0 + 1u < p.tokens) GEMV_Y_OUT(t0 + 1u, row) = sum1;
        if (t0 + 2u < p.tokens) GEMV_Y_OUT(t0 + 2u, row) = sum2;
        if (t0 + 3u < p.tokens) GEMV_Y_OUT(t0 + 3u, row) = sum3;
    }
}

kernel void gemv_Q5_K_4(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t0 = tg.y * 4u;
    uint t1 = min(t0 + 1u, p.tokens - 1u);
    uint t2 = min(t0 + 2u, p.tokens - 1u);
    uint t3 = min(t0 + 3u, p.tokens - 1u);
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *x0 = x + uint64_t(t0) * p.cols;
    const device float *x1 = x + uint64_t(t1) * p.cols;
    const device float *x2 = x + uint64_t(t2) * p.cols;
    const device float *x3 = x + uint64_t(t3) * p.cols;
    uint nSub = p.cols >> 5u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        uint sb = it >> 3u;
        uint sub = it & 7u;
        const device uchar *b = wr + sb * 176u;
        float d = float(load_half(b));
        float dm = float(load_half(b + 2));
        const device uchar *sc = b + 4;
        uint s_i, m_i;
        if (sub < 4u) {
            s_i = sc[sub] & 63u;
            m_i = sc[sub + 4] & 63u;
        } else {
            uint k = sub - 4u;
            s_i = (sc[k + 8] & 15u) | ((sc[k] >> 6u) << 4u);
            m_i = (sc[k + 8] >> 4u) | ((sc[k + 4] >> 6u) << 4u);
        }
        float ds = d * float(s_i);
        float dmin = dm * float(m_i);
        const device uchar *qh = b + 16;
        const device uchar *qs = b + 48 + (sub >> 1u) * 32u;
        uint shift = (sub & 1u) * 4u;
        uint o = it * 32u;
        float s0 = 0.0f, xm0 = 0.0f, s1 = 0.0f, xm1 = 0.0f, s2 = 0.0f, xm2 = 0.0f, s3 = 0.0f, xm3 = 0.0f;
        for (uint i = 0; i < 32u; i += 4u) {
            float4 qv = float4(
                float(((qs[i] >> shift) & 15u) | (((qh[i] >> sub) & 1u) << 4u)),
                float(((qs[i+1] >> shift) & 15u) | (((qh[i+1] >> sub) & 1u) << 4u)),
                float(((qs[i+2] >> shift) & 15u) | (((qh[i+2] >> sub) & 1u) << 4u)),
                float(((qs[i+3] >> shift) & 15u) | (((qh[i+3] >> sub) & 1u) << 4u))
            );
            float4 v0 = *(const device float4 *)(x0 + o + i); s0 += dot(qv, v0); xm0 += v0.x + v0.y + v0.z + v0.w;
            float4 v1 = *(const device float4 *)(x1 + o + i); s1 += dot(qv, v1); xm1 += v1.x + v1.y + v1.z + v1.w;
            float4 v2 = *(const device float4 *)(x2 + o + i); s2 += dot(qv, v2); xm2 += v2.x + v2.y + v2.z + v2.w;
            float4 v3 = *(const device float4 *)(x3 + o + i); s3 += dot(qv, v3); xm3 += v3.x + v3.y + v3.z + v3.w;
        }
        acc0 += ds * s0 - dmin * xm0;
        acc1 += ds * s1 - dmin * xm1;
        acc2 += ds * s2 - dmin * xm2;
        acc3 += ds * s3 - dmin * xm3;
    }
    float sum0 = simd_sum(acc0), sum1 = simd_sum(acc1), sum2 = simd_sum(acc2), sum3 = simd_sum(acc3);
    if (lane == 0u) {
        GEMV_Y_OUT(t0, row) = sum0;
        if (t0 + 1u < p.tokens) GEMV_Y_OUT(t0 + 1u, row) = sum1;
        if (t0 + 2u < p.tokens) GEMV_Y_OUT(t0 + 2u, row) = sum2;
        if (t0 + 3u < p.tokens) GEMV_Y_OUT(t0 + 3u, row) = sum3;
    }
}

kernel void gemv_Q8_0_4(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    uint t0 = tg.y * 4u;
    uint t1 = min(t0 + 1u, p.tokens - 1u);
    uint t2 = min(t0 + 2u, p.tokens - 1u);
    uint t3 = min(t0 + 3u, p.tokens - 1u);
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *x0 = x + uint64_t(t0) * p.cols;
    const device float *x1 = x + uint64_t(t1) * p.cols;
    const device float *x2 = x + uint64_t(t2) * p.cols;
    const device float *x3 = x + uint64_t(t3) * p.cols;
    uint nBlk = p.cols >> 5u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = lane; b < nBlk; b += 32u) {
        const device uchar *bp = wr + b * 34u;
        float d = float(load_half(bp));
        const device int8_t *qs = (const device int8_t *)(bp + 2);
        uint o = b * 32u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint i = 0; i < 32u; i += 4u) {
            float4 qv = float4(qs[i], qs[i + 1u], qs[i + 2u], qs[i + 3u]);
            s0 += dot(qv, *(const device float4 *)(x0 + o + i));
            s1 += dot(qv, *(const device float4 *)(x1 + o + i));
            s2 += dot(qv, *(const device float4 *)(x2 + o + i));
            s3 += dot(qv, *(const device float4 *)(x3 + o + i));
        }
        acc0 += d * s0; acc1 += d * s1; acc2 += d * s2; acc3 += d * s3;
    }
    float sum0 = simd_sum(acc0), sum1 = simd_sum(acc1), sum2 = simd_sum(acc2), sum3 = simd_sum(acc3);
    if (lane == 0u) {
        GEMV_Y_OUT(t0, row) = sum0;
        if (t0 + 1u < p.tokens) GEMV_Y_OUT(t0 + 1u, row) = sum1;
        if (t0 + 2u < p.tokens) GEMV_Y_OUT(t0 + 2u, row) = sum2;
        if (t0 + 3u < p.tokens) GEMV_Y_OUT(t0 + 3u, row) = sum3;
    }
}

// Specialized 2-token weight-reuse kernels (scalar acc0/acc1, zero register spill)
kernel void gemv_IQ4_XS_2(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *x0 = x;
    const device float *x1 = x + p.cols;
    uint nSub = p.cols >> 5u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        uint sb = it >> 3u;
        uint sub = it & 7u;
        const device uchar *b = wr + sb * 136u;
        float d = float(load_half(b));
        uint hi = uint(b[2]) | (uint(b[3]) << 8);
        uint sc = ((b[4 + (sub >> 1)] >> ((sub & 1u) * 4u)) & 15u) | (((hi >> (sub * 2u)) & 3u) << 4u);
        float scale = d * (float(sc) - 32.0f);
        const device uchar *qs = b + 8 + sub * 16u;
        const device float *xs0 = x0 + it * 32u;
        const device float *xs1 = x1 + it * 32u;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint i = 0; i < 16u; i += 4u) {
            uint q0 = qs[i], q1 = qs[i + 1u], q2 = qs[i + 2u], q3 = qs[i + 3u];
            float4 lo = float4(IQ4_NL_LUT[q0 & 15u], IQ4_NL_LUT[q1 & 15u], IQ4_NL_LUT[q2 & 15u], IQ4_NL_LUT[q3 & 15u]);
            float4 h4 = float4(IQ4_NL_LUT[q0 >> 4u], IQ4_NL_LUT[q1 >> 4u], IQ4_NL_LUT[q2 >> 4u], IQ4_NL_LUT[q3 >> 4u]);
            s0 += dot(lo, *(const device float4 *)(xs0 + i)) + dot(h4, *(const device float4 *)(xs0 + 16u + i));
            s1 += dot(lo, *(const device float4 *)(xs1 + i)) + dot(h4, *(const device float4 *)(xs1 + 16u + i));
        }
        acc0 += scale * s0;
        acc1 += scale * s1;
    }
    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    if (lane == 0u) { GEMV_Y_OUT(0u, row) = sum0; GEMV_Y_OUT(1u, row) = sum1; }
}

kernel void gemv_Q5_K_2(
    const device uchar *W [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant GemvParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tg.x * 4u + sg;
    if (row >= p.rows) return;
    const device uchar *wr = W + uint64_t(row + p.rowOffset) * p.rowBytes;
    const device float *x0 = x;
    const device float *x1 = x + p.cols;
    uint nSub = p.cols >> 5u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint it = lane; it < nSub; it += 32u) {
        uint sb = it >> 3u;
        uint sub = it & 7u;
        const device uchar *b = wr + sb * 176u;
        float d = float(load_half(b));
        float dm = float(load_half(b + 2));
        const device uchar *sc = b + 4;
        uint s_i, m_i;
        if (sub < 4u) {
            s_i = sc[sub] & 63u;
            m_i = sc[sub + 4] & 63u;
        } else {
            uint k = sub - 4u;
            s_i = (sc[k + 8] & 15u) | ((sc[k] >> 6u) << 4u);
            m_i = (sc[k + 8] >> 4u) | ((sc[k + 4] >> 6u) << 4u);
        }
        float ds = d * float(s_i);
        float dmin = dm * float(m_i);
        const device uchar *qh = b + 16;
        const device uchar *qs = b + 48 + (sub >> 1u) * 32u;
        uint shift = (sub & 1u) * 4u;
        const device float *xs0 = x0 + it * 32u;
        const device float *xs1 = x1 + it * 32u;
        float s0 = 0.0f, xm0 = 0.0f, s1 = 0.0f, xm1 = 0.0f;
        for (uint i = 0; i < 32u; i += 4u) {
            float4 qv = float4(
                float(((qs[i] >> shift) & 15u) | (((qh[i] >> sub) & 1u) << 4u)),
                float(((qs[i+1] >> shift) & 15u) | (((qh[i+1] >> sub) & 1u) << 4u)),
                float(((qs[i+2] >> shift) & 15u) | (((qh[i+2] >> sub) & 1u) << 4u)),
                float(((qs[i+3] >> shift) & 15u) | (((qh[i+3] >> sub) & 1u) << 4u))
            );
            float4 xv0 = *(const device float4 *)(xs0 + i);
            float4 xv1 = *(const device float4 *)(xs1 + i);
            s0 += dot(qv, xv0); xm0 += xv0.x + xv0.y + xv0.z + xv0.w;
            s1 += dot(qv, xv1); xm1 += xv1.x + xv1.y + xv1.z + xv1.w;
        }
        acc0 += ds * s0 - dmin * xm0;
        acc1 += ds * s1 - dmin * xm1;
    }
    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    if (lane == 0u) { GEMV_Y_OUT(0u, row) = sum0; GEMV_Y_OUT(1u, row) = sum1; }
}

// ---- Core Qwen4 ops: RMSNorm, SwiGLU, Elementwise, PLE, MoE TopK, Argmax ----

struct NormParams {
    uint32_t size;
    uint32_t groups;
    uint32_t inStride;
    uint32_t inGroup;
    uint32_t outStride;
    uint32_t outGroup;
    uint32_t wGroupStride;
    float eps;
};

// Grid: (tokens * groups, 1, 1), threadgroup: (256, 1, 1)
kernel void rms_norm(
    const device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NormParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint t = tg / p.groups;
    uint g = tg % p.groups;
    uint row_off = (p.groups == 1u && p.wGroupStride > 0u) ? (p.wGroupStride - 1u) : 0u;
    const device float *xr = x + ulong(t + row_off) * p.inStride + g * p.inGroup;
    device float *yr = y + ulong(t) * p.outStride + g * p.outGroup;
    const device float *wr = w + g * p.wGroupStride;
    float s = 0.0f;
    for (uint i = tid; i < p.size; i += 256u) {
        float v = xr[i];
        s += v * v;
    }
    s = simd_sum(s);
    threadgroup float sgSum[8];
    if (lane == 0u) sgSum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (tid < 8u) total = sgSum[tid];
    total = simd_sum(total);
    if (tid == 0u) sgSum[0] = rsqrt(total / float(p.size) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sgSum[0];
    for (uint i = tid; i < p.size; i += 256u) {
        yr[i] = xr[i] * inv * wr[i];
    }
}

kernel void silu_mul(
    const device float *a [[buffer(0)]],
    device float *b [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    uint id [[thread_position_in_grid]])
{
    if (id < n) {
        float v = a[id];
        b[id] = (v / (1.0f + exp(-v))) * b[id];
    }
}

struct ElemParams {
    uint32_t n;
    uint32_t width;
    uint32_t streams;
    uint32_t mode;
    float scale;
};

static inline float sigf(float x) { return 1.0f / (1.0f + exp(-x)); }

kernel void qwen4_element(
    const device float *a [[buffer(0)]],
    const device float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant ElemParams &p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    if (p.mode == 0u) {
        float x = a[i] * p.scale;
        y[i] = x * sigf(x);
    } else if (p.mode == 1u) {
        uint t = i / p.width;
        uint col = i % p.width;
        float sum = 0.0f;
        for (uint h = 0u; h < p.streams; h++) {
            uint j = (t * p.streams + h) * p.width + col;
            sum += a[j] * sigf(b[j]);
        }
        y[i] = sum / float(p.streams);
    } else if (p.mode == 2u) {
        uint stream = i / p.width;
        uint t = stream / p.streams;
        uint s = stream % p.streams;
        y[i] += a[t * p.width + (i % p.width)] * (2.0f * sigf(b[t * p.streams + s] * p.scale));
    } else if (p.mode == 3u) {
        y[i] = a[i] * sigf(b[i]);
    } else if (p.mode == 5u) {
        uint t = i / (p.width * p.streams);
        y[i] = a[t * p.width + (i % p.width)];
    } else if (p.mode == 7u) {
        y[i] += a[i] * sigf(b[i / p.width]);
    }
}

// MoE top-8 softmax router (1 threadgroup per token, 256 threads)
kernel void moe_topk(
    const device float *scores [[buffer(0)]],
    device uint32_t *topIds [[buffer(1)]],
    device float *topWeights [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sv[256];
    threadgroup uint32_t si[256];
    float x = scores[t * 256u + tid];
    sv[tid] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Max for softmax stability
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) sv[tid] = max(sv[tid], sv[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = sv[0];
    float ex = exp(x - mx);
    sv[tid] = ex;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) sv[tid] += sv[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float prob = ex / sv[0];
    threadgroup float pArr[256];
    pArr[tid] = prob;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float sum8;
    threadgroup uint32_t chosen[8];
    threadgroup float chosenW[8];
    if (tid == 0u) sum8 = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 8u; k++) {
        sv[tid] = pArr[tid];
        si[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                    sv[tid] = sv[tid + s];
                    si[tid] = si[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            uint32_t best = si[0];
            chosen[k] = best;
            chosenW[k] = sv[0];
            sum8 += sv[0];
            pArr[best] = -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 8u) {
        topIds[t * 8u + tid] = chosen[tid];
        topWeights[t * 8u + tid] = chosenW[tid] / (sum8 > 0.0f ? sum8 : 1.0f);
    }
}

// PLE gate + conv (Layer 2)
kernel void ple_gate(
    const device float *k [[buffer(0)]],
    const device float *q [[buffer(1)]],
    const device float *v [[buffer(2)]],
    device float *y [[buffer(3)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    float s = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) s += k[h * 2048u + i] * q[h * 2048u + i];
    s = simd_sum(s);
    threadgroup float sgSum[8];
    if (lane == 0u) sgSum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = tid < 8u ? sgSum[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0u) {
        float score = total / sqrt(2048.0f);
        float sgn = score > 0.0f ? 1.0f : (score < 0.0f ? -1.0f : 0.0f);
        sgSum[0] = 1.0f / (1.0f + exp(-sgn * sqrt(max(abs(score), 1e-6f))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = sgSum[0];
    for (uint i = tid; i < 2048u; i += 256u) y[h * 2048u + i] = v[i] * gate;
}

kernel void ple_conv(
    const device float *x [[buffer(0)]],
    const device float *w [[buffer(1)]],
    device float *history [[buffer(2)]],
    device float *residual [[buffer(3)]],
    const device float *gated [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    const uint n = 8192u;
    if (i >= n) return;
    float sum = x[i] * w[i * 4u + 3u];
    for (uint j = 0u; j < 3u; j++) {
        sum += history[j * 3u * n + i] * w[i * 4u + j];
    }
    residual[i] += gated[i] + sum / (1.0f + exp(-sum));
    for (uint j = 0u; j < 8u; j++) history[j * n + i] = history[(j + 1u) * n + i];
    history[8u * n + i] = x[i];
}

// ---- Gated DeltaNet (30 recurrent layers) ----

struct ConvParams { uint32_t tokens; uint32_t channels; uint32_t saveSnaps; uint32_t pad; };

kernel void delta_conv(
    const device float *x [[buffer(0)]],
    const device float *wt [[buffer(1)]],
    device float *state [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant ConvParams &p [[buffer(4)]],
    device float *snapState [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.channels) return;
    float st0 = state[0u * p.channels + c];
    float st1 = state[1u * p.channels + c];
    float st2 = state[2u * p.channels + c];
    float w0 = wt[c * 4u + 0u], w1 = wt[c * 4u + 1u], w2 = wt[c * 4u + 2u], w3 = wt[c * 4u + 3u];
    for (uint t = 0u; t < p.tokens; t++) {
        float xt = x[t * p.channels + c];
        float s = w0 * st0 + w1 * st1 + w2 * st2 + w3 * xt;
        y[t * p.channels + c] = s / (1.0f + exp(-s));
        st0 = st1; st1 = st2; st2 = xt;
        if (p.saveSnaps && t + 1u < p.tokens) {
            uint64_t base = uint64_t(t) * 3u * p.channels;
            snapState[base + 0u * p.channels + c] = st0;
            snapState[base + 1u * p.channels + c] = st1;
            snapState[base + 2u * p.channels + c] = st2;
        }
    }
    state[0u * p.channels + c] = st0;
    state[1u * p.channels + c] = st1;
    state[2u * p.channels + c] = st2;
}

static inline float softplusf(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

struct RecParams { uint32_t tokens; uint32_t saveSnaps; };

// 32 value heads, 16 key heads, head_dim = 128. Grid: (32, 1, 1), TG: (128, 1, 1)
kernel void delta_recurrence(
    const device float *qkv [[buffer(0)]],
    const device float *ab [[buffer(1)]],
    const device float *head [[buffer(2)]],
    device float *S [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant RecParams &p [[buffer(5)]],
    device float *snapS [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]],
    uint j [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint kh = h & 15u;
    float s[128];
    for (uint k = 0u; k < 128u; k++) s[k] = S[(h * 128u + k) * 128u + j];
    threadgroup float qs[128];
    threadgroup float ks[128];
    threadgroup float sgQ[4];
    threadgroup float sgK[4];
    for (uint t = 0u; t < p.tokens; t++) {
        uint row = t * 8192u;
        float q = qkv[row + kh * 128u + j];
        float kk = qkv[row + 2048u + kh * 128u + j];
        float v = qkv[row + 4096u + h * 128u + j];
        float qq = simd_sum(q * q);
        float k2 = simd_sum(kk * kk);
        if (lane == 0u) { sgQ[sg] = qq; sgK[sg] = k2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totQ = sgQ[0] + sgQ[1] + sgQ[2] + sgQ[3];
        float totK = sgK[0] + sgK[1] + sgK[2] + sgK[3];
        qs[j] = q * rsqrt(totQ + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
        ks[j] = kk * rsqrt(totK + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // GGUF ssm_beta_alpha stores beta (0..31) then alpha (32..63)
        float b = ab[t * 64u + h];
        float a = ab[t * 64u + 32u + h];
        float beta = 1.0f / (1.0f + exp(-b));
        float decay = exp(head[h] * softplusf(a + head[32u + h]));
        float kv = 0.0f;
        for (uint k = 0u; k < 128u; k++) { s[k] *= decay; kv += s[k] * ks[k]; }
        float delta = (v - kv) * beta;
        float o = 0.0f;
        for (uint k = 0u; k < 128u; k++) { s[k] += ks[k] * delta; o += s[k] * qs[k]; }
        out[t * 4096u + h * 128u + j] = o;
        if (p.saveSnaps && t + 1u < p.tokens) {
            device float *dst = snapS + uint64_t(t) * (32u * 128u * 128u);
            for (uint k = 0u; k < 128u; k++) dst[(h * 128u + k) * 128u + j] = s[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k = 0u; k < 128u; k++) S[(h * 128u + k) * 128u + j] = s[k];
}

// ---- Partial RoPE + Group-32 Q8_0 KV + Dense / QSA Sparse Attention ----

struct RopeParams { uint32_t tokens; uint32_t heads; uint32_t stride; uint32_t headStride; uint32_t pos; };

kernel void partial_rope(
    device float *x [[buffer(0)]],
    const device float *invFreq [[buffer(1)]],
    constant RopeParams &p [[buffer(2)]],
    uint wg [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]])
{
    uint t = wg / p.heads;
    uint h = wg % p.heads;
    float ang = float(p.pos + t) * invFreq[i];
    float c = cos(ang), s = sin(ang);
    uint b = t * p.stride + h * p.headStride;
    float x1 = x[b + i], x2 = x[b + i + 32u];
    x[b + i] = x1 * c - x2 * s;
    x[b + i + 32u] = x2 * c + x1 * s;
}

struct KvParams { uint32_t tokens; uint32_t pos; uint32_t capacity; uint32_t kvHeads; };

kernel void kv_store_q8(
    const device float *src [[buffer(0)]],
    device uint32_t *dst [[buffer(1)]],
    constant KvParams &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint kv = tg.x;
    uint t = tg.y;
    float val = src[(t * p.kvHeads + kv) * 256u + d];
    float amax = simd_max(abs(val));
    half scH = half(amax / 127.0f);
    float sc = float(scH);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int qi = clamp(int(rint(val * inv)), -127, 127);
    threadgroup half scales[8];
    threadgroup uint32_t q8[256];
    if (lane == 0u) scales[sg] = scH;
    q8[d] = uint32_t(qi & 255);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint64_t base = (uint64_t(kv) * p.capacity + p.pos + t) * 68ULL;
    if (d < 4u) {
        dst[base + d] = uint32_t(as_type<uint16_t>(scales[d * 2u])) | (uint32_t(as_type<uint16_t>(scales[d * 2u + 1u])) << 16);
    }
    if (d < 64u) {
        uint o = d * 4u;
        dst[base + 4u + d] = q8[o] | (q8[o + 1u] << 8) | (q8[o + 2u] << 16) | (q8[o + 3u] << 24);
    }
}

static inline float read_q8_kv(const device uint32_t *buf, uint64_t row, uint d) {
    uint64_t base = row * 68ULL;
    uint g = d >> 5u;
    uint32_t sp = buf[base + (g >> 1u)];
    half sc = as_type<half>(uint16_t((g & 1u) ? (sp >> 16) : (sp & 0xffffu)));
    uint32_t w = buf[base + 4u + (d >> 2u)];
    int q = int(w << (24u - (d & 3u) * 8u)) >> 24;
    return float(q) * float(sc);
}

kernel void dense_attn_q8(
    const device float *Q [[buffer(0)]],
    const device uint32_t *K [[buffer(1)]],
    const device uint32_t *V [[buffer(2)]],
    const device float *QG [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant KvParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = tg.x;
    uint t = tg.y;
    uint kv = h >> 3u;
    uint qPos = p.pos + t;
    uint qOff = (t * 16u + h) * 256u + d;
    float qVal = Q[qOff];
    uint64_t kvBase = uint64_t(kv) * p.capacity;
    threadgroup float sgDot[8];
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (uint kPos = 0u; kPos <= qPos; kPos++) {
        uint64_t row = kvBase + kPos;
        float pd = simd_sum(qVal * read_q8_kv(K, row, d));
        if (lane == 0u) sgDot[sg] = pd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sgDot[0] + sgDot[1] + sgDot[2] + sgDot[3] + sgDot[4] + sgDot[5] + sgDot[6] + sgDot[7];
        float score = tot * 0.0625f;
        float mNew = max(m, score);
        float alpha = exp(m - mNew);
        float beta = exp(score - mNew);
        acc = acc * alpha + beta * read_q8_kv(V, row, d);
        l = l * alpha + beta;
        m = mNew;
    }
    float gate = QG[(t * 16u + h) * 512u + 256u + d];
    out[qOff] = (acc / l) / (1.0f + exp(-gate));
}

// Argmax over vocab (248320): 1 threadgroup per token, 256 threads
kernel void argmax_vocab(
    const device float *logits [[buffer(0)]],
    device uint32_t *outTok [[buffer(1)]],
    constant uint32_t &vocab [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const device float *row = logits + uint64_t(t) * vocab;
    float bestV = -1e30f;
    uint32_t bestI = 0u;
    for (uint i = tid; i < vocab; i += 256u) {
        float v = row[i];
        if (v > bestV) { bestV = v; bestI = i; }
    }
    threadgroup float sv[256];
    threadgroup uint32_t si[256];
    sv[tid] = bestV;
    si[tid] = bestI;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) outTok[t] = si[0];
}

// Gather BF16 token embedding and broadcast to 4 residual streams [tokens, 4, 2048]
kernel void embed_bf16_broadcast(
    const device uint16_t *embTable [[buffer(0)]],
    const device uint32_t *tokens [[buffer(1)]],
    device float *residual [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    if (c >= 2048u) return;
    uint32_t tok = tokens[t];
    float v = as_type<float>(uint32_t(embTable[uint64_t(tok) * 2048ULL + c]) << 16);
    for (uint h = 0u; h < 4u; h++) {
        residual[(t * 4u + h) * 2048u + c] = v;
    }
}

// QSA 4-token pooled key update + lightning indexer score + top-512 + sparse Q8_0 attention
struct PoolParams { uint32_t tokens; uint32_t pos; float eps; uint32_t pad; };

kernel void qsa_pool_update(
    const device float *kRaw [[buffer(0)]],
    const device float *kNorm [[buffer(1)]],
    const device float *freqs [[buffer(2)]],
    device float *ring [[buffer(3)]],
    device float *pool [[buffer(4)]],
    constant PoolParams &p [[buffer(5)]],
    uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float buf[128];
    threadgroup float sgS[4];
    for (uint t = 0u; t < p.tokens; t++) {
        uint pos = p.pos + t;
        uint slot = pos & 3u;
        ring[slot * 128u + d] = kRaw[t * 128u + d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (slot == 3u) {
            float mean = 0.25f * (ring[d] + ring[128u + d] + ring[256u + d] + ring[384u + d]);
            buf[d] = mean;
            float s = simd_sum(mean * mean);
            if (lane == 0u) sgS[sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt((sgS[0] + sgS[1] + sgS[2] + sgS[3]) / 128.0f + p.eps);
            buf[d] = mean * inv * kNorm[d];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float outVal = buf[d];
            if (d < 64u) {
                uint pair = d & 31u;
                float ang = float(pos) * freqs[pair];
                float cs = cos(ang), sn = sin(ang);
                float a = buf[pair], b = buf[pair + 32u];
                outVal = (d < 32u) ? (a * cs - b * sn) : (a * sn + b * cs);
            }
            pool[uint64_t(pos >> 2u) * 128ULL + d] = outVal;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qsa_score(
    const device float4 *q [[buffer(0)]],
    const device float4 *pool [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint32_t &nPools [[buffer(3)]],
    uint b [[thread_position_in_grid]])
{
    if (b >= nPools) return;
    uint64_t pb = uint64_t(b) * 32ULL;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = 0u; i < 32u; i++) {
        float4 kv = pool[pb + i];
        s0 += dot(q[i], kv);
        s1 += dot(q[32u + i], kv);
        s2 += dot(q[64u + i], kv);
        s3 += dot(q[96u + i], kv);
    }
    scores[b] = (max(s0, 0.0f) + max(s1, 0.0f) + max(s2, 0.0f) + max(s3, 0.0f)) * 0.08838834764831845f;
}

kernel void qsa_topk_512(
    const device float *scores [[buffer(0)]],
    device uint32_t *sel [[buffer(1)]],
    constant uint32_t &nPools [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sgMin[8], sgMax[8];
    threadgroup uint32_t sgCnt[8];
    threadgroup atomic_uint outCount;
    float lo = 1e30f, hi = -1e30f;
    for (uint i = tid; i < nPools; i += 256u) {
        float v = scores[i];
        lo = min(lo, v); hi = max(hi, v);
    }
    float mn = simd_min(lo), mx = simd_max(hi);
    if (lane == 0u) { sgMin[sg] = mn; sgMax[sg] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lo = sgMin[0]; hi = sgMax[0];
    for (uint k = 1u; k < 8u; k++) { lo = min(lo, sgMin[k]); hi = max(hi, sgMax[k]); }
    for (uint step = 0u; step < 20u; step++) {
        float mid = 0.5f * (lo + hi);
        uint c = 0u;
        for (uint i = tid; i < nPools; i += 256u) { if (scores[i] >= mid) c++; }
        uint sc = simd_sum(c);
        if (lane == 0u) sgCnt[sg] = sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = sgCnt[0]+sgCnt[1]+sgCnt[2]+sgCnt[3]+sgCnt[4]+sgCnt[5]+sgCnt[6]+sgCnt[7];
        if (tot >= 512u) lo = mid; else hi = mid;
    }
    float thresh = lo;
    if (tid == 0u) atomic_store_explicit(&outCount, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < nPools; i += 256u) {
        if (scores[i] > thresh) {
            uint idx = atomic_fetch_add_explicit(&outCount, 1u, memory_order_relaxed);
            if (idx < 512u) sel[idx] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < nPools; i += 256u) {
        if (scores[i] == thresh) {
            uint idx = atomic_fetch_add_explicit(&outCount, 1u, memory_order_relaxed);
            if (idx < 512u) sel[idx] = i;
        }
    }
}

kernel void qsa_sparse_attn_q8(
    const device float *Q [[buffer(0)]],
    const device uint32_t *K [[buffer(1)]],
    const device uint32_t *V [[buffer(2)]],
    const device float *QG [[buffer(3)]],
    const device uint32_t *sel [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant KvParams &p [[buffer(6)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint kv = h >> 3u;
    float qVal = Q[h * 256u + d];
    uint tailStart = p.pos & (~3u);
    uint tailLen = (p.pos - tailStart) + 1u;
    uint totalKeys = 2048u + tailLen;
    uint64_t kvBase = uint64_t(kv) * p.capacity;
    threadgroup float sgDot[8];
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (uint ki = 0u; ki < totalKeys; ki++) {
        uint kPos = (ki < 2048u) ? (sel[ki >> 2u] * 4u + (ki & 3u)) : (tailStart + (ki - 2048u));
        uint64_t row = kvBase + kPos;
        float pd = simd_sum(qVal * read_q8_kv(K, row, d));
        if (lane == 0u) sgDot[sg] = pd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sgDot[0] + sgDot[1] + sgDot[2] + sgDot[3] + sgDot[4] + sgDot[5] + sgDot[6] + sgDot[7];
        float score = tot * 0.0625f;
        float mNew = max(m, score);
        float alpha = exp(m - mNew);
        float beta = exp(score - mNew);
        acc = acc * alpha + beta * read_q8_kv(V, row, d);
        l = l * alpha + beta;
        m = mNew;
    }
    float gate = QG[h * 512u + 256u + d];
    out[h * 256u + d] = (acc / l) / (1.0f + exp(-gate));
}

// Gather single Q4_0 token embedding [2048] (64 blocks of 18 bytes = 1152 bytes/row)
kernel void embed_q4_0(
    const device uchar *embTable [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint32_t &token [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 2048u) return;
    uint blk = gid >> 5u;
    uint off = gid & 31u;
    const device uchar *b = embTable + uint64_t(token) * 1152ULL + blk * 18u;
    float d = float(as_type<half>(uint16_t(uint16_t(b[0]) | (uint16_t(b[1]) << 8))));
    uchar q = b[2u + (off & 15u)];
    int v = (off < 16u) ? int(q & 15u) - 8 : int(q >> 4u) - 8;
    out[gid] = d * float(v);
}

// MTP concat: build [4, 4096] where row s = [e_norm(2048), h_norm[s](2048)]
kernel void mtp_concat(
    const device float *e [[buffer(0)]],
    const device float *h [[buffer(1)]],
    device float *y [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 16384u) return;
    uint s = gid >> 12u;
    uint c = gid & 4095u;
    y[gid] = (c < 2048u) ? e[c] : h[s * 2048u + (c - 2048u)];
}

// ---- Native Metal DFlash2 Drafter Kernels ----

struct DfTapParams { uint32_t count, D, nt, tapIdx; };
kernel void df_tap_copy(
    const device float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant DfTapParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    uint total = p.count * p.D;
    if (i >= total) return;
    uint r = i / p.D;
    uint c = i % p.D;
    dst[(r * p.nt + p.tapIdx) * p.D + c] = src[i];
}

struct DfConvParams { uint32_t rows, D, gs, kpOff, baseOff, G, pad0, pad1; };
kernel void df_conv(
    const device float *x [[buffer(0)]],
    const device float *kp [[buffer(1)]],
    const device float *baseW [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant DfConvParams &p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    uint total = p.rows * p.D;
    if (i >= total) return;
    uint r = i / p.D;
    uint c = i % p.D;
    uint g = c / p.gs;
    uint kpBase = r * (4u * p.G) + p.kpOff + g;
    float k0 = baseW[p.baseOff + c] + kp[kpBase];
    float k1 = baseW[p.baseOff + p.D + c] + kp[kpBase + p.G];
    float xv = x[i];
    float xp = (r > 0u) ? x[(r - 1u) * p.D + c] : 0.0f;
    y[i] = k0 * xv + k1 * xp;
}

struct DfRopeParams { uint32_t rows, heads, hd, pos0; float theta; uint32_t p0, p1, p2; };
kernel void df_rope(
    device float *x [[buffer(0)]],
    constant DfRopeParams &p [[buffer(1)]],
    uint idx [[thread_position_in_grid]])
{
    uint half_d = p.hd >> 1u;
    uint total = p.rows * p.heads * half_d;
    if (idx >= total) return;
    uint j = idx % half_d;
    uint rh = idx / half_d;
    uint h = rh % p.heads;
    uint r = rh / p.heads;
    float pos = float(p.pos0 + r);
    float inv = pow(p.theta, -2.0f * float(j) / float(p.hd));
    float ang = pos * inv;
    float cs = cos(ang), sn = sin(ang);
    uint base = (r * p.heads + h) * p.hd;
    float a = x[base + j];
    float b = x[base + half_d + j];
    x[base + j] = a * cs - b * sn;
    x[base + half_d + j] = a * sn + b * cs;
}

struct DfKvParams { uint32_t rows, kvHeads, hd, cap, pos0, p0, p1, p2; };
kernel void df_kv_store(
    const device float *kIn [[buffer(0)]],
    const device float *vIn [[buffer(1)]],
    device float *kCache [[buffer(2)]],
    device float *vCache [[buffer(3)]],
    constant DfKvParams &p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    uint total = p.rows * p.kvHeads * p.hd;
    if (i >= total) return;
    uint d = i % p.hd;
    uint rh = i / p.hd;
    uint h = rh % p.kvHeads;
    uint r = rh / p.kvHeads;
    uint slot = (p.pos0 + r) % p.cap;
    uint dst = (h * p.cap + slot) * p.hd + d;
    kCache[dst] = kIn[i];
    vCache[dst] = vIn[i];
}

struct DfAttnParams { uint32_t rows, heads, kvHeads, hd, cap, pos0, causal; float scale; };
kernel void df_causal_attn(
    const device float *q [[buffer(0)]],
    const device float *kCache [[buffer(1)]],
    const device float *vCache [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant DfAttnParams &p [[buffer(4)]],
    uint2 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint h = wg.x;
    uint r = wg.y;
    uint kvh = h / (p.heads / p.kvHeads);
    uint qBase = (r * p.heads + h) * p.hd;
    float qVal = (tid < p.hd) ? q[qBase + tid] : 0.0f;
    uint endPos = p.causal ? (p.pos0 + r) : (p.pos0 + p.rows - 1u);
    uint startPos = (endPos + 1u > p.cap) ? (endPos + 1u - p.cap) : 0u;
    uint len = endPos - startPos + 1u;
    threadgroup float sgDot[4];
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (uint t = 0u; t < len; t++) {
        uint slot = (startPos + t) % p.cap;
        uint kBase = (kvh * p.cap + slot) * p.hd;
        float pd = simd_sum(qVal * kCache[kBase + tid]);
        if (lane == 0u) sgDot[sg] = pd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = (sgDot[0] + sgDot[1] + sgDot[2] + sgDot[3]) * p.scale;
        float mNew = max(m, sc);
        float alpha = exp(m - mNew);
        float beta = exp(sc - mNew);
        acc = acc * alpha + beta * vCache[kBase + tid];
        l = l * alpha + beta;
        m = mNew;
    }
    if (tid < p.hd) out[qBase + tid] = acc / l;
}

kernel void df_add(
    device float *a [[buffer(0)]],
    const device float *b [[buffer(1)]],
    constant uint32_t &n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < n) a[i] += b[i];
}

struct DfTopkParams { uint32_t V, K, splits, pad; };
kernel void df_topk_pass1(
    const device float *logits [[buffer(0)]],
    device float *sc [[buffer(1)]],
    constant DfTopkParams &p [[buffer(2)]],
    uint2 wg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint r = wg.x;
    uint g = wg.y;
    uint per = (p.V + p.splits - 1u) / p.splits;
    uint lo = g * per;
    uint hi = min(p.V, lo + per);
    float lv[16];
    uint32_t lidx[16];
    uint m = 0u;
    uint64_t rowOff = uint64_t(r) * p.V;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float x = logits[rowOff + i];
        if (m == p.K && (x < lv[p.K - 1u] || (x == lv[p.K - 1u] && i >= lidx[p.K - 1u]))) continue;
        uint at = (m < p.K) ? m : (p.K - 1u);
        if (m < p.K) m++;
        while (at > 0u && (x > lv[at - 1u] || (x == lv[at - 1u] && i < lidx[at - 1u]))) {
            lv[at] = lv[at - 1u];
            lidx[at] = lidx[at - 1u];
            at--;
        }
        lv[at] = x;
        lidx[at] = i;
    }
    threadgroup float sv[256];
    threadgroup uint32_t si[256];
    threadgroup uint32_t st[256];
    threadgroup uint32_t win;
    uint outBase = (r * p.splits + g) * (2u * p.K);
    uint head = 0u;
    for (uint k = 0u; k < p.K; k++) {
        sv[tid] = (head < m) ? lv[head] : -1e30f;
        si[tid] = (head < m) ? lidx[head] : 0x7fffffffu;
        st[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                float a = sv[tid + off]; uint ia = si[tid + off];
                float b = sv[tid]; uint ib = si[tid];
                if (a > b || (a == b && ia < ib)) {
                    sv[tid] = a; si[tid] = ia; st[tid] = st[tid + off];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            sc[outBase + k] = sv[0];
            sc[outBase + p.K + k] = as_type<float>(si[0]);
            win = st[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win) head++;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void df_topk_pass2(
    const device float *sc [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant DfTopkParams &p [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n = p.splits * p.K;
    uint rowOff = r * p.splits * (2u * p.K);
    float lv[16];
    uint32_t lidx[16];
    uint m = 0u;
    for (uint i = tid; i < n; i += 256u) {
        uint g = i / p.K;
        uint kk = i % p.K;
        float x = sc[rowOff + g * (2u * p.K) + kk];
        uint c = as_type<uint32_t>(sc[rowOff + g * (2u * p.K) + p.K + kk]);
        if (m == p.K && (x < lv[p.K - 1u] || (x == lv[p.K - 1u] && c >= lidx[p.K - 1u]))) continue;
        uint at = (m < p.K) ? m : (p.K - 1u);
        if (m < p.K) m++;
        while (at > 0u && (x > lv[at - 1u] || (x == lv[at - 1u] && c < lidx[at - 1u]))) {
            lv[at] = lv[at - 1u];
            lidx[at] = lidx[at - 1u];
            at--;
        }
        lv[at] = x;
        lidx[at] = c;
    }
    threadgroup float sv[256];
    threadgroup uint32_t si[256];
    threadgroup uint32_t st[256];
    threadgroup uint32_t win;
    uint outBase = r * (2u * p.K);
    uint head = 0u;
    for (uint k = 0u; k < p.K; k++) {
        sv[tid] = (head < m) ? lv[head] : -1e30f;
        si[tid] = (head < m) ? lidx[head] : 0x7fffffffu;
        st[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                float a = sv[tid + off]; uint ia = si[tid + off];
                float b = sv[tid]; uint ib = si[tid];
                if (a > b || (a == b && ia < ib)) {
                    sv[tid] = a; si[tid] = ia; st[tid] = st[tid + off];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            out[outBase + k] = sv[0];
            out[outBase + p.K + k] = as_type<float>(si[0]);
            win = st[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win) head++;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}



