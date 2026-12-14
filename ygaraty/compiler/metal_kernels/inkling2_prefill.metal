#include <metal_stdlib>
using namespace metal;

constant short KVALUES_IQ4NL_P[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline float ink_p_sum128(float v, uint tid, threadgroup float *sums) {
    float part = simd_sum(v);
    if ((tid & 31u) == 0u) sums[tid >> 5u] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sums[0] + sums[1] + sums[2] + sums[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

static inline float iq4nl_p_dot4(device const uchar *b, uint lane4, float4 v0, float4 v1) {
    float d = float(*reinterpret_cast<device const half *>(b));
    uchar4 pk = *reinterpret_cast<device const packed_uchar4 *>(b + 2u + 4u * lane4);
    float4 q0 = float4(KVALUES_IQ4NL_P[pk.x & 15u], KVALUES_IQ4NL_P[pk.y & 15u],
                       KVALUES_IQ4NL_P[pk.z & 15u], KVALUES_IQ4NL_P[pk.w & 15u]);
    float4 q1 = float4(KVALUES_IQ4NL_P[pk.x >> 4u], KVALUES_IQ4NL_P[pk.y >> 4u],
                       KVALUES_IQ4NL_P[pk.z >> 4u], KVALUES_IQ4NL_P[pk.w >> 4u]);
    return d * (dot(q0, v0) + dot(q1, v1));
}

static inline float q8_0_p_dot4(device const uchar *b, uint lane8, float4 v) {
    float d = float(*reinterpret_cast<device const half *>(b));
    char4 q = *reinterpret_cast<device const packed_char4 *>(b + 2u + 4u * lane8);
    return d * dot(float4(q), v);
}

// ---------------------------------------------------------------------------
// 1. Batched Q8_0 Embedding + RMSNorm -> streams[0 * T * H + t * H]
// ---------------------------------------------------------------------------
struct InkEmbedBParams {
    uint hidden, rowBytes;
    float eps;
    uint T;
};

kernel void ink_embed_q8_0_b(device const uint *ids [[buffer(0)]],
                             device const uchar *W [[buffer(1)]],
                             device const float *w_norm [[buffer(2)]],
                             device float *streams [[buffer(3)]],
                             constant InkEmbedBParams &p [[buffer(4)]],
                             uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.T) return;
    threadgroup float sums[4];
    uint tok = ids[t];
    device const uchar *row = W + ulong(tok) * p.rowBytes;
    device float *out = streams + ulong(t) * p.hidden;
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        uint blk = i >> 5u;
        uint off = i & 31u;
        device const uchar *b = row + blk * 34u;
        float d = float(*reinterpret_cast<device const half *>(b));
        float v = d * float(reinterpret_cast<device const char *>(b + 2u)[off]);
        out[i] = v;
        sq += v * v;
    }
    float inv = rsqrt(ink_p_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        out[i] = out[i] * inv * w_norm[i];
    }
}

// ---------------------------------------------------------------------------
// 2. Batched Block Attention Residual Mix & Fused Mix + RMSNorm
//    streams layout: [slot, T, hidden], dst layout: [q, T, hidden]
// ---------------------------------------------------------------------------
struct InkMixBParams {
    uint hidden, meta, dstOff;
    float eps;
    uint slots[8];
};

kernel void ink_mix_b(device const float *streams [[buffer(0)]],
                      device const float *query [[buffer(1)]],
                      device float *dst [[buffer(2)]],
                      constant InkMixBParams &p [[buffer(3)]],
                      uint t [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    uint nSlots = p.meta & 0xffu;
    uint nQueries = (p.meta >> 8u) & 0xffu;
    uint T = p.meta >> 16u;
    if (t >= T) return;
    threadgroup float sums[4];
    threadgroup float sh_inv_rms[8];
    threadgroup float sh_weights[4][8];
    float inv_sqrt_h = rsqrt(float(p.hidden));

    for (uint s = 0u; s < nSlots; ++s) {
        device const float *st = streams + (ulong(p.slots[s]) * T + t) * p.hidden;
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden; i += 128u) {
            float v = st[i];
            sq += v * v;
        }
        float inv = rsqrt(ink_p_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
        if (tid == 0u) sh_inv_rms[s] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0u; q < nQueries; ++q) {
        device const float *qv = query + ulong(q) * p.hidden;
        float max_s = -INFINITY;
        float sc[8];
        for (uint s = 0u; s < nSlots; ++s) {
            device const float *st = streams + (ulong(p.slots[s]) * T + t) * p.hidden;
            float acc = 0.0f;
            for (uint i = tid; i < p.hidden; i += 128u) {
                acc += st[i] * qv[i];
            }
            float val = ink_p_sum128(acc, tid, sums) * sh_inv_rms[s] * inv_sqrt_h;
            sc[s] = val;
            if (val > max_s) max_s = val;
        }
        if (tid == 0u) {
            float den = 0.0f;
            for (uint s = 0u; s < nSlots; ++s) {
                float e = exp(sc[s] - max_s);
                sh_weights[q][s] = e;
                den += e;
            }
            for (uint s = 0u; s < nSlots; ++s) sh_weights[q][s] /= den;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float *out = dst + (ulong(q) * T + t) * p.hidden;
        for (uint i = tid; i < p.hidden; i += 128u) {
            float acc = 0.0f;
            for (uint s = 0u; s < nSlots; ++s) {
                acc += sh_weights[q][s] * (streams[(ulong(p.slots[s]) * T + t) * p.hidden + i] * sh_inv_rms[s]);
            }
            out[i] = acc;
        }
    }
}

kernel void ink_mix_norm_b(device const float *streams [[buffer(0)]],
                           device const float *query [[buffer(1)]],
                           device const float *w_norm [[buffer(2)]],
                           device float *dst [[buffer(3)]],
                           constant InkMixBParams &p [[buffer(4)]],
                           uint t [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint nSlots = p.meta & 0xffu;
    uint T = p.meta >> 16u;
    if (t >= T) return;
    threadgroup float sums[4];
    threadgroup float sh_inv_rms[8];
    threadgroup float sh_weights[8];
    float inv_sqrt_h = rsqrt(float(p.hidden));

    for (uint s = 0u; s < nSlots; ++s) {
        device const float *st = streams + (ulong(p.slots[s]) * T + t) * p.hidden;
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden; i += 128u) {
            float v = st[i];
            sq += v * v;
        }
        float inv = rsqrt(ink_p_sum128(sq, tid, sums) / float(p.hidden) + 1e-6f);
        if (tid == 0u) sh_inv_rms[s] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_s = -INFINITY;
    float sc[8];
    for (uint s = 0u; s < nSlots; ++s) {
        device const float *st = streams + (ulong(p.slots[s]) * T + t) * p.hidden;
        float acc = 0.0f;
        for (uint i = tid; i < p.hidden; i += 128u) {
            acc += st[i] * query[i];
        }
        float val = ink_p_sum128(acc, tid, sums) * sh_inv_rms[s] * inv_sqrt_h;
        sc[s] = val;
        if (val > max_s) max_s = val;
    }
    if (tid == 0u) {
        float den = 0.0f;
        for (uint s = 0u; s < nSlots; ++s) {
            float e = exp(sc[s] - max_s);
            sh_weights[s] = e;
            den += e;
        }
        for (uint s = 0u; s < nSlots; ++s) sh_weights[s] /= den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out = dst + ulong(p.dstOff) + ulong(t) * p.hidden;
    float sq_o = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < nSlots; ++s) {
            acc += sh_weights[s] * (streams[(ulong(p.slots[s]) * T + t) * p.hidden + i] * sh_inv_rms[s]);
        }
        out[i] = acc;
        sq_o += acc * acc;
    }
    float inv_o = rsqrt(ink_p_sum128(sq_o, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        out[i] = out[i] * inv_o * w_norm[i];
    }
}

// ---------------------------------------------------------------------------
// 3. Batched Loop Controllers (1-way and 3-way) & RMSNorm (1-way and 3-way)
// ---------------------------------------------------------------------------
struct InkCtrlBParams {
    uint hidden, gateRank, xOff, mOff;
    uint outOff;
    float eps;
    uint T, pad0;
};

kernel void ink_ctrl_down_b(device const float *x_buf [[buffer(0)]],
                            device const float *m_buf [[buffer(1)]],
                            device const float *w_down [[buffer(2)]],
                            device float *g_out [[buffer(3)]],
                            constant InkCtrlBParams &p [[buffer(4)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint r = tg.x, t = tg.y;
    if (r >= p.gateRank || t >= p.T) return;
    device const float *x = x_buf + ulong(p.xOff) + ulong(t) * p.hidden;
    device const float *m = m_buf + ulong(p.mOff) + ulong(t) * p.hidden;
    device const float *wd = w_down + ulong(r) * (2u * p.hidden);
    threadgroup float sums[4];
    float sq_x = 0.0f, sq_m = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float vx = x[i], vm = m[i];
        sq_x += vx * vx;
        sq_m += vm * vm;
    }
    float inv_x = rsqrt(ink_p_sum128(sq_x, tid, sums) / float(p.hidden) + p.eps);
    float inv_m = rsqrt(ink_p_sum128(sq_m, tid, sums) / float(p.hidden) + p.eps);
    float acc = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        acc += (x[i] * inv_x) * wd[i] + (m[i] * inv_m) * wd[p.hidden + i];
    }
    float tot = ink_p_sum128(acc, tid, sums);
    if (tid == 0u) g_out[ulong(t) * p.gateRank + r] = tot;
}

kernel void ink_ctrl_mix_b(device const float *x_buf [[buffer(0)]],
                           device const float *m_buf [[buffer(1)]],
                           device const float *w_gain [[buffer(2)]],
                           device const float *w_forget [[buffer(3)]],
                           device const float *g_in [[buffer(4)]],
                           device float *out_buf [[buffer(5)]],
                           constant InkCtrlBParams &p [[buffer(6)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint idx = gid.x, t = gid.y;
    if (idx >= p.hidden || t >= p.T) return;
    device const float *wg = w_gain + ulong(idx) * p.gateRank;
    device const float *wf = w_forget + ulong(idx) * p.gateRank;
    device const float *g = g_in + ulong(t) * p.gateRank;
    float sg = 0.0f, sf = 0.0f;
    for (uint r = 0u; r < p.gateRank; ++r) {
        float gv = g[r];
        sg += wg[r] * gv;
        sf += wf[r] * gv;
    }
    float vx = x_buf[ulong(p.xOff) + ulong(t) * p.hidden + idx];
    float vm = m_buf[ulong(p.mOff) + ulong(t) * p.hidden + idx];
    out_buf[ulong(p.outOff) + ulong(t) * p.hidden + idx] = vx - tanh(sf) * vx + tanh(sg) * vm;
}

struct InkCtrl3BParams {
    uint hidden, gateRank, xOff0, xOff1;
    uint xOff2;
    float eps;
    uint T, pad0;
};

kernel void ink_ctrl_down3_b(device const float *x_buf [[buffer(0)]],
                             device const float *m_buf [[buffer(1)]],
                             device const float *wd0 [[buffer(2)]],
                             device const float *wd1 [[buffer(3)]],
                             device const float *wd2 [[buffer(4)]],
                             device float *g_out [[buffer(5)]],
                             constant InkCtrl3BParams &p [[buffer(6)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint r = tg.x, j = tg.y, t = tg.z;
    if (r >= p.gateRank || j >= 3u || t >= p.T) return;
    uint xOff = (j == 0u) ? p.xOff0 : ((j == 1u) ? p.xOff1 : p.xOff2);
    device const float *x = x_buf + ulong(xOff) + ulong(t) * p.hidden;
    device const float *m = m_buf + (ulong(j) * p.T + t) * p.hidden;
    device const float *wd_base = (j == 0u) ? wd0 : ((j == 1u) ? wd1 : wd2);
    device const float *wd = wd_base + ulong(r) * (2u * p.hidden);
    threadgroup float sums[4];
    float sq_x = 0.0f, sq_m = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float vx = x[i], vm = m[i];
        sq_x += vx * vx;
        sq_m += vm * vm;
    }
    float inv_x = rsqrt(ink_p_sum128(sq_x, tid, sums) / float(p.hidden) + p.eps);
    float inv_m = rsqrt(ink_p_sum128(sq_m, tid, sums) / float(p.hidden) + p.eps);
    float acc = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        acc += (x[i] * inv_x) * wd[i] + (m[i] * inv_m) * wd[p.hidden + i];
    }
    float tot = ink_p_sum128(acc, tid, sums);
    if (tid == 0u) g_out[(ulong(j) * p.T + t) * p.gateRank + r] = tot;
}

kernel void ink_ctrl_mix3_b(device const float *x_buf [[buffer(0)]],
                            device const float *m_buf [[buffer(1)]],
                            device const float *wg0 [[buffer(2)]],
                            device const float *wf0 [[buffer(3)]],
                            device const float *wg1 [[buffer(4)]],
                            device const float *wf1 [[buffer(5)]],
                            device const float *wg2 [[buffer(6)]],
                            device const float *wf2 [[buffer(7)]],
                            device const float *g_in [[buffer(8)]],
                            device float *out_buf [[buffer(9)]],
                            constant InkCtrl3BParams &p [[buffer(10)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint idx = gid.x, j = gid.y, t = gid.z;
    if (idx >= p.hidden || j >= 3u || t >= p.T) return;
    uint xOff = (j == 0u) ? p.xOff0 : ((j == 1u) ? p.xOff1 : p.xOff2);
    device const float *wg_base = (j == 0u) ? wg0 : ((j == 1u) ? wg1 : wg2);
    device const float *wf_base = (j == 0u) ? wf0 : ((j == 1u) ? wf1 : wf2);
    device const float *wg = wg_base + ulong(idx) * p.gateRank;
    device const float *wf = wf_base + ulong(idx) * p.gateRank;
    device const float *g = g_in + (ulong(j) * p.T + t) * p.gateRank;
    float sg = 0.0f, sf = 0.0f;
    for (uint r = 0u; r < p.gateRank; ++r) {
        float gv = g[r];
        sg += wg[r] * gv;
        sf += wf[r] * gv;
    }
    float vx = x_buf[ulong(xOff) + ulong(t) * p.hidden + idx];
    float vm = m_buf[(ulong(j) * p.T + t) * p.hidden + idx];
    out_buf[(ulong(j) * p.T + t) * p.hidden + idx] = vx - tanh(sf) * vx + tanh(sg) * vm;
}

struct InkNormBParams {
    uint hidden, srcOff, dstOff;
    float eps;
};

kernel void ink_rms_norm_b(device const float *src [[buffer(0)]],
                           device const float *w [[buffer(1)]],
                           device float *dst [[buffer(2)]],
                           constant InkNormBParams &p [[buffer(3)]],
                           uint t [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    device const float *x = src + ulong(p.srcOff) + ulong(t) * p.hidden;
    device float *y = dst + ulong(p.dstOff) + ulong(t) * p.hidden;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrt(ink_p_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        y[i] = x[i] * inv * w[i];
    }
}

struct InkNorm3BParams {
    uint hidden, srcOff0, srcOff1, srcOff2;
    float eps;
    uint T, pad0, pad1;
};

kernel void ink_rms_norm3_b(device const float *src [[buffer(0)]],
                            device const float *w0 [[buffer(1)]],
                            device const float *w1 [[buffer(2)]],
                            device const float *w2 [[buffer(3)]],
                            device float *dst [[buffer(4)]],
                            constant InkNorm3BParams &p [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint j = tg.x, t = tg.y;
    if (j >= 3u || t >= p.T) return;
    uint soff = (j == 0u) ? p.srcOff0 : ((j == 1u) ? p.srcOff1 : p.srcOff2);
    device const float *w = (j == 0u) ? w0 : ((j == 1u) ? w1 : w2);
    device const float *x = src + ulong(soff) + ulong(t) * p.hidden;
    device float *y = dst + (ulong(j) * p.T + t) * p.hidden;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrt(ink_p_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        y[i] = x[i] * inv * w[i];
    }
}

// ---------------------------------------------------------------------------
// 4. Batched Weight-Reusing Q8_0 GEMM (8 tokens per weight load!)
// ---------------------------------------------------------------------------
struct InkGemmParams {
    uint rows, cols, rowBytes, T;
    uint xOff, pad0, pad1, pad2;
};

kernel void ink_gemm_q8_0(device const uchar *W [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant InkGemmParams &p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg.x * 4u + simd;
    uint t0 = tg.y * 8u;
    if (row >= p.rows || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint kb = p.cols >> 5u;
    uint lane8 = lane & 7u;
    uint c4 = p.cols >> 2u;
    device const uchar *wr = W + ulong(row) * p.rowBytes;
    device const float4 *xb = reinterpret_cast<device const float4 *>(x + ulong(p.xOff) + ulong(t0) * p.cols);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane >> 3u; k < kb; k += 4u) {
        device const uchar *b = wr + k * 34u;
        float d = float(*reinterpret_cast<device const half *>(b));
        float4 q = float4(*reinterpret_cast<device const packed_char4 *>(b + 2u + 4u * lane8)) * d;
        uint off = 8u * k + lane8;
        if (nt == 8u) {
            acc[0] += dot(q, xb[off]);
            acc[1] += dot(q, xb[c4 + off]);
            acc[2] += dot(q, xb[2u * c4 + off]);
            acc[3] += dot(q, xb[3u * c4 + off]);
            acc[4] += dot(q, xb[4u * c4 + off]);
            acc[5] += dot(q, xb[5u * c4 + off]);
            acc[6] += dot(q, xb[6u * c4 + off]);
            acc[7] += dot(q, xb[7u * c4 + off]);
        } else {
            for (uint i = 0u; i < nt; ++i) {
                acc[i] += dot(q, xb[ulong(i) * c4 + off]);
            }
        }
    }
    for (uint i = 0u; i < nt; ++i) {
        float s = simd_sum(acc[i]);
        if (lane == 0u) y[ulong(t0 + i) * p.rows + row] = s;
    }
}

// ---------------------------------------------------------------------------
// 5. Batched Register-Resident Causal Depthwise Convs (KV + Post-Conv Stream)
// ---------------------------------------------------------------------------
struct InkConvBParams {
    uint channels, K, heads, hasDyn;
    uint T, pad0, pad1, pad2;
};

kernel void ink_kv_conv_b(device const float *k_raw [[buffer(0)]],
                          device const float *v_raw [[buffer(1)]],
                          device const float *wk [[buffer(2)]],
                          device const float *wv [[buffer(3)]],
                          device const float *dyn_k [[buffer(4)]],
                          device const float *dyn_v [[buffer(5)]],
                          device float *hist_kv [[buffer(6)]],
                          device float *k_buf [[buffer(7)]],
                          device float *v_buf [[buffer(8)]],
                          constant InkConvBParams &p [[buffer(9)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x, is_v = gid.y;
    if (c >= p.channels || is_v >= 2u) return;
    uint K = p.K, C = p.channels;
    device const float *x = (is_v == 0u) ? k_raw : v_raw;
    device const float *w = (is_v == 0u) ? wk : wv;
    device const float *dyn = (is_v == 0u) ? dyn_k : dyn_v;
    device float *hist = hist_kv + is_v * max(K - 1u, 1u) * C;
    device float *out = (is_v == 0u) ? k_buf : v_buf;
    float w0 = w[ulong(c) * K + 0u];
    float w1 = (K > 1u) ? w[ulong(c) * K + 1u] : 0.0f;
    float w2 = (K > 2u) ? w[ulong(c) * K + 2u] : 0.0f;
    float w3 = (K > 3u) ? w[ulong(c) * K + 3u] : 0.0f;
    float h0 = (K > 1u) ? hist[0u * C + c] : 0.0f;
    float h1 = (K > 2u) ? hist[1u * C + c] : 0.0f;
    float h2 = (K > 3u) ? hist[2u * C + c] : 0.0f;
    float scale = rsqrt(float((p.hasDyn != 0u ? 2u : 1u) * K + 1u));
    uint head = (p.hasDyn != 0u) ? (c / (C / p.heads)) : 0u;
    uint d_stride = p.heads * K;

    for (uint t = 0u; t < p.T; ++t) {
        float cur = x[ulong(t) * C + c];
        float acc = (K == 4u) ? (h0 * w0 + h1 * w1 + h2 * w2 + cur * w3)
                              : (cur * w[ulong(c) * K + (K - 1u)]);
        if (p.hasDyn != 0u) {
            device const float *dt = dyn + ulong(t) * d_stride + head * K;
            if (K == 4u) {
                acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
            } else {
                acc += cur * dt[0];
            }
        }
        out[ulong(t) * C + c] = (cur + acc) * scale;
        h0 = h1; h1 = h2; h2 = cur;
    }
    if (K > 1u) hist[0u * C + c] = h0;
    if (K > 2u) hist[1u * C + c] = h1;
    if (K > 3u) hist[2u * C + c] = h2;
}

struct InkPostConvBParams {
    uint channels, K, dstSlot, srcSlot;
    uint mode, T, pad0, pad1;
};

kernel void ink_post_conv_stream_b(device const float *x [[buffer(0)]],
                                   device const float *w [[buffer(1)]],
                                   device float *hist [[buffer(2)]],
                                   device float *streams [[buffer(3)]],
                                   constant InkPostConvBParams &p [[buffer(4)]],
                                   uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    uint K = p.K, C = p.channels;
    float w0 = w[ulong(c) * K + 0u];
    float w1 = (K > 1u) ? w[ulong(c) * K + 1u] : 0.0f;
    float w2 = (K > 2u) ? w[ulong(c) * K + 2u] : 0.0f;
    float w3 = (K > 3u) ? w[ulong(c) * K + 3u] : 0.0f;
    float h0 = (K > 1u) ? hist[0u * C + c] : 0.0f;
    float h1 = (K > 2u) ? hist[1u * C + c] : 0.0f;
    float h2 = (K > 3u) ? hist[2u * C + c] : 0.0f;
    float scale = rsqrt(float(K + 1u));
    ulong dst_base = ulong(p.dstSlot) * p.T * C + c;
    ulong src_base = ulong(p.srcSlot) * p.T * C + c;

    for (uint t = 0u; t < p.T; ++t) {
        float cur = x[ulong(t) * C + c];
        float acc = (K == 4u) ? (h0 * w0 + h1 * w1 + h2 * w2 + cur * w3)
                              : (cur * w[ulong(c) * K + (K - 1u)]);
        float val = (cur + acc) * scale;
        if (p.mode == 0u) {
            streams[dst_base + ulong(t) * C] = val;
        } else {
            streams[dst_base + ulong(t) * C] = streams[src_base + ulong(t) * C] + val;
        }
        h0 = h1; h1 = h2; h2 = cur;
    }
    if (K > 1u) hist[0u * C + c] = h0;
    if (K > 2u) hist[1u * C + c] = h1;
    if (K > 3u) hist[2u * C + c] = h2;
}

kernel void ink_moe_reduce_conv_stream_b(device const float *moe_down [[buffer(0)]],
                                         device const float *w [[buffer(1)]],
                                         device float *hist [[buffer(2)]],
                                         device float *streams [[buffer(3)]],
                                         constant InkPostConvBParams &p [[buffer(4)]],
                                         uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    uint K = p.K, C = p.channels, topK = p.mode;
    float w0 = w[ulong(c) * K + 0u];
    float w1 = (K > 1u) ? w[ulong(c) * K + 1u] : 0.0f;
    float w2 = (K > 2u) ? w[ulong(c) * K + 2u] : 0.0f;
    float w3 = (K > 3u) ? w[ulong(c) * K + 3u] : 0.0f;
    float h0 = (K > 1u) ? hist[0u * C + c] : 0.0f;
    float h1 = (K > 2u) ? hist[1u * C + c] : 0.0f;
    float h2 = (K > 3u) ? hist[2u * C + c] : 0.0f;
    float scale = rsqrt(float(K + 1u));
    ulong dst_base = ulong(p.dstSlot) * p.T * C + c;
    ulong src_base = ulong(p.srcSlot) * p.T * C + c;

    for (uint t = 0u; t < p.T; ++t) {
        float cur = 0.0f;
        ulong base_s = ulong(t) * topK;
        for (uint s = 0u; s < topK; ++s) {
            cur += moe_down[(base_s + s) * C + c];
        }
        float acc = (K == 4u) ? (h0 * w0 + h1 * w1 + h2 * w2 + cur * w3)
                              : (cur * w[ulong(c) * K + (K - 1u)]);
        float val = (cur + acc) * scale;
        streams[dst_base + ulong(t) * C] = streams[src_base + ulong(t) * C] + val;
        h0 = h1; h1 = h2; h2 = cur;
    }
    if (K > 1u) hist[0u * C + c] = h0;
    if (K > 2u) hist[1u * C + c] = h1;
    if (K > 3u) hist[2u * C + c] = h2;
}

// ---------------------------------------------------------------------------
// 6. Batched QKV Prep (L2 clip + log_scale + V RMSNorm + FP16 KV write)
// ---------------------------------------------------------------------------
struct InkQkvBParams {
    uint heads, kvHeads, headDim, relDim;
    uint pos, capacity, sliding, logFloor;
    float qkClip, relClip, logAlpha, eps;
};

kernel void ink_qkv_prep_b(device float *q_buf [[buffer(0)]],
                           device const float *k_buf [[buffer(1)]],
                           device const float *v_buf [[buffer(2)]],
                           device float *r_buf [[buffer(3)]],
                           device const float *q_clip [[buffer(4)]],
                           device const float *r_clip [[buffer(5)]],
                           device half *kv_cache [[buffer(6)]],
                           constant InkQkvBParams &p [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint j [[thread_index_in_threadgroup]]) {
    uint g = tg.x, t = tg.y;
    uint pos_t = p.pos + t;
    threadgroup float sums[4];
    float tau = (p.sliding != 0u) ? 1.0f
        : (1.0f + p.logAlpha * log(max(1.0f, float(pos_t + 1u) / float(p.logFloor))));
    ulong kv_stride = ulong(p.kvHeads) * p.headDim;

    if (g < p.heads) {
        uint h = g;
        ulong base = ulong(t) * p.heads * p.headDim + h * p.headDim;
        float v = (j < p.headDim) ? (q_buf[base + j] * q_clip[h * p.headDim + j]) : 0.0f;
        float norm = sqrt(ink_p_sum128(v * v, j, sums)) + 1e-6f;
        float sc = min(1.0f, p.qkClip / norm) * tau;
        if (j < p.headDim) q_buf[base + j] = v * sc;
    } else if (g < p.heads + p.kvHeads) {
        uint kh = g - p.heads;
        ulong base = ulong(t) * kv_stride + kh * p.headDim;
        float v = (j < p.headDim) ? k_buf[base + j] : 0.0f;
        float norm = sqrt(ink_p_sum128(v * v, j, sums)) + 1e-6f;
        float sc = min(1.0f, p.qkClip / norm);
        if (j < p.headDim) {
            kv_cache[ulong(pos_t) * kv_stride + kh * p.headDim + j] = half(v * sc);
        }
    } else if (g < p.heads + 2u * p.kvHeads) {
        uint vh = g - p.heads - p.kvHeads;
        ulong base = ulong(t) * kv_stride + vh * p.headDim;
        float v = (j < p.headDim) ? v_buf[base + j] : 0.0f;
        float inv = rsqrt(ink_p_sum128(v * v, j, sums) / float(p.headDim) + p.eps);
        if (j < p.headDim) {
            kv_cache[ulong(p.capacity + pos_t) * kv_stride + vh * p.headDim + j] = half(v * inv);
        }
    } else {
        uint h = g - p.heads - 2u * p.kvHeads;
        if (h >= p.heads) return;
        ulong base = ulong(t) * p.heads * p.relDim + h * p.relDim;
        float v = (j < p.relDim) ? (r_buf[base + j] * r_clip[h * p.relDim + j]) : 0.0f;
        float norm = sqrt(ink_p_sum128(v * v, j, sums)) + 1e-6f;
        float sc = min(1.0f, p.relClip / norm) * tau;
        if (j < p.relDim) r_buf[base + j] = v * sc;
    }
}

// ---------------------------------------------------------------------------
// 7. Batched Fused Causal GQA + Relative Bias + Zero Sink + Sigmoid Gate
// ---------------------------------------------------------------------------
struct InkAttnBParams {
    uint heads, kvHeads, headDim, relDim;
    uint pos, window, extent, capacity;
    uint T, pad0, pad1, pad2;
};

kernel void ink_attn_b(device const float *q_buf [[buffer(0)]],
                       device const half *kv [[buffer(1)]],
                       device const float *r_buf [[buffer(2)]],
                       device const float *rel_bias [[buffer(3)]],
                       device const float *sinks [[buffer(4)]],
                       device const float *gate_buf [[buffer(5)]],
                       device float *out [[buffer(6)]],
                       constant InkAttnBParams &p [[buffer(7)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint head = tg.x, t = tg.y;
    if (head >= p.heads || t >= p.T) return;
    uint pos_t = p.pos + t;
    uint min_pos = (p.window > 0u && pos_t + 1u > p.window) ? (pos_t + 1u - p.window) : 0u;
    uint kid = head / (p.heads / p.kvHeads);
    uint stride = p.kvHeads * p.headDim;
    ulong v_off4 = (ulong(p.capacity) * stride) >> 2u;
    uint vec4_h = p.headDim >> 2u;
    uint vec4_r = p.relDim >> 2u;
    float inv_sqrt_d = rsqrt(float(p.headDim));

    ulong q_off = ulong(t) * p.heads * p.headDim + head * p.headDim;
    ulong r_off = ulong(t) * p.heads * p.relDim + head * p.relDim;
    float4 qa = (lane < vec4_h) ? reinterpret_cast<device const float4 *>(q_buf + q_off)[lane] : float4(0.0f);
    float4 ra = (lane < vec4_r) ? reinterpret_cast<device const float4 *>(r_buf + r_off)[lane] : float4(0.0f);
    float sink_val = sinks[ulong(t) * p.heads + head];

    // Zero-sink initialization: exp(0) in denominator with zero value
    float high = 0.0f, den = 1.0f;
    float4 va = float4(0.0f);

    for (uint s = min_pos; s <= pos_t; ++s) {
        device const half4 *k = reinterpret_cast<device const half4 *>(kv + ulong(s) * stride + kid * p.headDim);
        device const half4 *v = k + v_off4;
        float4 ka = (lane < vec4_h) ? float4(k[lane]) : float4(0.0f);
        float4 v0 = (lane < vec4_h) ? float4(v[lane]) : float4(0.0f);
        uint dist = pos_t - s;
        float4 rb = (dist < p.extent && lane < vec4_r)
            ? reinterpret_cast<device const float4 *>(rel_bias + ulong(dist) * p.relDim)[lane]
            : float4(0.0f);
        float score = simd_sum(dot(qa, ka)) * inv_sqrt_d + simd_sum(dot(ra, rb)) - sink_val;
        float next = max(high, score), prev = exp(high - next), w = exp(score - next);
        va = va * prev + w * v0;
        den = den * prev + w;
        high = next;
    }

    if (lane < vec4_h) {
        float4 g = reinterpret_cast<device const float4 *>(gate_buf + q_off)[lane];
        float4 sig = 1.0f / (1.0f + exp(-g));
        reinterpret_cast<device float4 *>(out + q_off)[lane] = (va / den) * sig;
    }
}

// ---------------------------------------------------------------------------
// 8. Batched MoE Router + Expert-Grouped FGU & Down GEMMs
// ---------------------------------------------------------------------------
struct InkRouterBParams {
    uint hidden, experts, topK, hasBias;
    float expertScale;
    uint T, pad0, pad1;
};

kernel void ink_router_topk_b(device const float *x [[buffer(0)]],
                              device const float *w_router [[buffer(1)]],
                              device const float *exp_bias [[buffer(2)]],
                              device uint *top_ids [[buffer(3)]],
                              device float *top_weights [[buffer(4)]],
                              constant InkRouterBParams &p [[buffer(5)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.T) return;
    threadgroup float sh_prob[256];
    threadgroup float sh_sel[256];
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    device const float *xt = x + ulong(t) * p.hidden;

    for (uint e = simd; e < p.experts; e += 4u) {
        device const float *rw = w_router + ulong(e) * p.hidden;
        float acc = 0.0f;
        for (uint i = lane; i < p.hidden; i += 32u) acc += rw[i] * xt[i];
        float logit = simd_sum(acc);
        if (lane == 0u) {
            float pr = 1.0f / (1.0f + exp(-logit));
            sh_prob[e] = pr;
            sh_sel[e] = (p.hasBias != 0u) ? (pr + exp_bias[e]) : pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        uint chosen_e[16];
        float chosen_w[16];
        float wsum = 0.0f;
        uint k_lim = min(p.topK, 16u);
        for (uint s = 0u; s < k_lim; ++s) {
            float my_s = -INFINITY;
            uint my_e = 0xffffffffu;
            for (uint e = lane; e < p.experts; e += 32u) {
                float sv = sh_sel[e];
                if (sv > my_s) { my_s = sv; my_e = e; }
            }
            float best_s = simd_max(my_s);
            uint best_e = simd_min((my_s == best_s) ? my_e : 0xffffffffu);
            if (lane == 0u) {
                float w = sh_prob[best_e];
                chosen_e[s] = best_e;
                chosen_w[s] = w;
                wsum += w;
                sh_sel[best_e] = -INFINITY;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float inv_w = p.expertScale / (wsum + 1e-20f);
            ulong ob = ulong(t) * p.topK;
            for (uint s = 0u; s < k_lim; ++s) {
                top_ids[ob + s] = chosen_e[s];
                top_weights[ob + s] = chosen_w[s] * inv_w;
            }
        }
    }
}

struct InkMoeBParams {
    uint hidden, expertFfn, meta, rowBytes;
    uint expBytes;
    float beta, linBeta;
    uint pad0;
};

#define DEFINE_INK_FGU_B(SUFFIX, IS_IQ4) \
kernel void ink_fgu_##SUFFIX##_b(device const uchar *Wgu [[buffer(0)]], \
                                 device const float *x [[buffer(1)]], \
                                 device const uint *top_ids [[buffer(2)]], \
                                 device float *mid [[buffer(3)]], \
                                 constant InkMoeBParams &p [[buffer(4)]], \
                                 uint2 tg [[threadgroup_position_in_grid]], \
                                 uint tid [[thread_index_in_threadgroup]], \
                                 uint simd [[simdgroup_index_in_threadgroup]], \
                                 uint lane [[thread_index_in_simdgroup]]) { \
    uint topK = p.meta & 0xffu; \
    uint T = p.meta >> 8u; \
    uint e = tg.y; \
    threadgroup uint hit_tok[64]; \
    threadgroup uint hit_slot[64]; \
    threadgroup uint n_hits; \
    if (tid == 0u) { \
        uint cnt = 0u; \
        for (uint t = 0u; t < T; ++t) { \
            for (uint s = 0u; s < topK; ++s) { \
                if (top_ids[t * topK + s] == e) { \
                    hit_tok[cnt] = t; \
                    hit_slot[cnt] = s; \
                    cnt++; \
                    break; \
                } \
            } \
        } \
        n_hits = cnt; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint nh = n_hits; \
    if (nh == 0u) return; \
    uint row0 = tg.x * 8u + simd * 2u; \
    if (row0 >= p.expertFfn) return; \
    bool has_r1 = (row0 + 1u) < p.expertFfn; \
    uint kb = p.hidden >> 5u; \
    uint h4 = p.hidden >> 2u; \
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x); \
    device const uchar *ebase = Wgu + ulong(e) * p.expBytes; \
    device const uchar *g0 = ebase + ulong(row0) * p.rowBytes; \
    device const uchar *g1 = has_r1 ? (g0 + p.rowBytes) : g0; \
    device const uchar *u0 = ebase + ulong(p.expertFfn + row0) * p.rowBytes; \
    device const uchar *u1 = has_r1 ? (u0 + p.rowBytes) : u0; \
    for (uint b0 = 0u; b0 < nh; b0 += 4u) { \
        uint nb = min(4u, nh - b0); \
        uint t0 = hit_tok[b0]; \
        uint t1 = (nb > 1u) ? hit_tok[b0 + 1u] : t0; \
        uint t2 = (nb > 2u) ? hit_tok[b0 + 2u] : t0; \
        uint t3 = (nb > 3u) ? hit_tok[b0 + 3u] : t0; \
        float sg0[4] = {0,0,0,0}, sg1[4] = {0,0,0,0}, su0[4] = {0,0,0,0}, su1[4] = {0,0,0,0}; \
        if (IS_IQ4) { \
            uint lane4 = lane & 3u; \
            for (uint k = lane >> 2u; k < kb; k += 8u) { \
                uint boff = k * 18u; \
                uint xoff = 8u * k + lane4; \
                float4 a0 = x4[ulong(t0)*h4 + xoff], a1 = x4[ulong(t0)*h4 + xoff + 4u]; \
                float4 b_0 = x4[ulong(t1)*h4 + xoff], b_1 = x4[ulong(t1)*h4 + xoff + 4u]; \
                float4 c0 = x4[ulong(t2)*h4 + xoff], c1 = x4[ulong(t2)*h4 + xoff + 4u]; \
                float4 d0 = x4[ulong(t3)*h4 + xoff], d1 = x4[ulong(t3)*h4 + xoff + 4u]; \
                device const uchar *p_g0 = g0 + boff; \
                float dg0 = float(*reinterpret_cast<device const half *>(p_g0)); \
                uchar4 pkg0 = *reinterpret_cast<device const packed_uchar4 *>(p_g0 + 2u + 4u * lane4); \
                float4 qg00 = float4(KVALUES_IQ4NL_P[pkg0.x&15u],KVALUES_IQ4NL_P[pkg0.y&15u],KVALUES_IQ4NL_P[pkg0.z&15u],KVALUES_IQ4NL_P[pkg0.w&15u]) * dg0; \
                float4 qg01 = float4(KVALUES_IQ4NL_P[pkg0.x>>4u],KVALUES_IQ4NL_P[pkg0.y>>4u],KVALUES_IQ4NL_P[pkg0.z>>4u],KVALUES_IQ4NL_P[pkg0.w>>4u]) * dg0; \
                sg0[0] += dot(qg00, a0) + dot(qg01, a1); \
                sg0[1] += dot(qg00, b_0) + dot(qg01, b_1); \
                sg0[2] += dot(qg00, c0) + dot(qg01, c1); \
                sg0[3] += dot(qg00, d0) + dot(qg01, d1); \
                device const uchar *p_g1 = g1 + boff; \
                float dg1 = float(*reinterpret_cast<device const half *>(p_g1)); \
                uchar4 pkg1 = *reinterpret_cast<device const packed_uchar4 *>(p_g1 + 2u + 4u * lane4); \
                float4 qg10 = float4(KVALUES_IQ4NL_P[pkg1.x&15u],KVALUES_IQ4NL_P[pkg1.y&15u],KVALUES_IQ4NL_P[pkg1.z&15u],KVALUES_IQ4NL_P[pkg1.w&15u]) * dg1; \
                float4 qg11 = float4(KVALUES_IQ4NL_P[pkg1.x>>4u],KVALUES_IQ4NL_P[pkg1.y>>4u],KVALUES_IQ4NL_P[pkg1.z>>4u],KVALUES_IQ4NL_P[pkg1.w>>4u]) * dg1; \
                sg1[0] += dot(qg10, a0) + dot(qg11, a1); \
                sg1[1] += dot(qg10, b_0) + dot(qg11, b_1); \
                sg1[2] += dot(qg10, c0) + dot(qg11, c1); \
                sg1[3] += dot(qg10, d0) + dot(qg11, d1); \
                device const uchar *p_u0 = u0 + boff; \
                float du0 = float(*reinterpret_cast<device const half *>(p_u0)); \
                uchar4 pku0 = *reinterpret_cast<device const packed_uchar4 *>(p_u0 + 2u + 4u * lane4); \
                float4 qu00 = float4(KVALUES_IQ4NL_P[pku0.x&15u],KVALUES_IQ4NL_P[pku0.y&15u],KVALUES_IQ4NL_P[pku0.z&15u],KVALUES_IQ4NL_P[pku0.w&15u]) * du0; \
                float4 qu01 = float4(KVALUES_IQ4NL_P[pku0.x>>4u],KVALUES_IQ4NL_P[pku0.y>>4u],KVALUES_IQ4NL_P[pku0.z>>4u],KVALUES_IQ4NL_P[pku0.w>>4u]) * du0; \
                su0[0] += dot(qu00, a0) + dot(qu01, a1); \
                su0[1] += dot(qu00, b_0) + dot(qu01, b_1); \
                su0[2] += dot(qu00, c0) + dot(qu01, c1); \
                su0[3] += dot(qu00, d0) + dot(qu01, d1); \
                device const uchar *p_u1 = u1 + boff; \
                float du1 = float(*reinterpret_cast<device const half *>(p_u1)); \
                uchar4 pku1 = *reinterpret_cast<device const packed_uchar4 *>(p_u1 + 2u + 4u * lane4); \
                float4 qu10 = float4(KVALUES_IQ4NL_P[pku1.x&15u],KVALUES_IQ4NL_P[pku1.y&15u],KVALUES_IQ4NL_P[pku1.z&15u],KVALUES_IQ4NL_P[pku1.w&15u]) * du1; \
                float4 qu11 = float4(KVALUES_IQ4NL_P[pku1.x>>4u],KVALUES_IQ4NL_P[pku1.y>>4u],KVALUES_IQ4NL_P[pku1.z>>4u],KVALUES_IQ4NL_P[pku1.w>>4u]) * du1; \
                su1[0] += dot(qu10, a0) + dot(qu11, a1); \
                su1[1] += dot(qu10, b_0) + dot(qu11, b_1); \
                su1[2] += dot(qu10, c0) + dot(qu11, c1); \
                su1[3] += dot(qu10, d0) + dot(qu11, d1); \
            } \
        } else { \
            uint lane8 = lane & 7u; \
            for (uint k = lane >> 3u; k < kb; k += 4u) { \
                uint boff = k * 34u; \
                uint xoff = 8u * k + lane8; \
                float4 a = x4[ulong(t0)*h4 + xoff], bv = x4[ulong(t1)*h4 + xoff]; \
                float4 cv = x4[ulong(t2)*h4 + xoff], dv = x4[ulong(t3)*h4 + xoff]; \
                float4 qg0 = float4(*reinterpret_cast<device const packed_char4 *>(g0 + boff + 2u + 4u*lane8)) * float(*reinterpret_cast<device const half *>(g0 + boff)); \
                sg0[0]+=dot(qg0,a); sg0[1]+=dot(qg0,bv); sg0[2]+=dot(qg0,cv); sg0[3]+=dot(qg0,dv); \
                float4 qg1 = float4(*reinterpret_cast<device const packed_char4 *>(g1 + boff + 2u + 4u*lane8)) * float(*reinterpret_cast<device const half *>(g1 + boff)); \
                sg1[0]+=dot(qg1,a); sg1[1]+=dot(qg1,bv); sg1[2]+=dot(qg1,cv); sg1[3]+=dot(qg1,dv); \
                float4 qu0 = float4(*reinterpret_cast<device const packed_char4 *>(u0 + boff + 2u + 4u*lane8)) * float(*reinterpret_cast<device const half *>(u0 + boff)); \
                su0[0]+=dot(qu0,a); su0[1]+=dot(qu0,bv); su0[2]+=dot(qu0,cv); su0[3]+=dot(qu0,dv); \
                float4 qu1 = float4(*reinterpret_cast<device const packed_char4 *>(u1 + boff + 2u + 4u*lane8)) * float(*reinterpret_cast<device const half *>(u1 + boff)); \
                su1[0]+=dot(qu1,a); su1[1]+=dot(qu1,bv); su1[2]+=dot(qu1,cv); su1[3]+=dot(qu1,dv); \
            } \
        } \
        for (uint bi = 0u; bi < nb; ++bi) { \
            float g0s = simd_sum(sg0[bi]), g1s = simd_sum(sg1[bi]); \
            float u0s = simd_sum(su0[bi]), u1s = simd_sum(su1[bi]); \
            if (lane == 0u) { \
                ulong mbase = (ulong(hit_tok[b0 + bi]) * topK + hit_slot[b0 + bi]) * p.expertFfn + row0; \
                mid[mbase] = (p.beta * tanh(g0s / p.beta)) * (1.0f / (1.0f + exp(-g0s))) * (p.linBeta * tanh(u0s / p.linBeta)); \
                if (has_r1) { \
                    mid[mbase + 1u] = (p.beta * tanh(g1s / p.beta)) * (1.0f / (1.0f + exp(-g1s))) * (p.linBeta * tanh(u1s / p.linBeta)); \
                } \
            } \
        } \
    } \
}

DEFINE_INK_FGU_B(iq4nl, true)
DEFINE_INK_FGU_B(q8_0, false)

#define DEFINE_INK_DOWN_B(SUFFIX, IS_IQ4) \
kernel void ink_down_##SUFFIX##_b(device const uchar *Wd [[buffer(0)]], \
                                  device const float *mid [[buffer(1)]], \
                                  device const uint *top_ids [[buffer(2)]], \
                                  device const float *top_weights [[buffer(3)]], \
                                  device float *moe_down [[buffer(4)]], \
                                  constant InkMoeBParams &p [[buffer(5)]], \
                                  uint2 tg [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]], \
                                  uint simd [[simdgroup_index_in_threadgroup]], \
                                  uint lane [[thread_index_in_simdgroup]]) { \
    uint topK = p.meta & 0xffu; \
    uint T = p.meta >> 8u; \
    uint e = tg.y; \
    threadgroup uint hit_ts[64]; \
    threadgroup float hit_w[64]; \
    threadgroup uint n_hits; \
    if (tid == 0u) { \
        uint cnt = 0u; \
        for (uint t = 0u; t < T; ++t) { \
            for (uint s = 0u; s < topK; ++s) { \
                uint ts = t * topK + s; \
                if (top_ids[ts] == e) { \
                    hit_ts[cnt] = ts; \
                    hit_w[cnt] = top_weights[ts]; \
                    cnt++; \
                    break; \
                } \
            } \
        } \
        n_hits = cnt; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint nh = n_hits; \
    if (nh == 0u) return; \
    uint row0 = tg.x * 8u + simd * 2u; \
    if (row0 >= p.hidden) return; \
    bool has_r1 = (row0 + 1u) < p.hidden; \
    uint kb = p.expertFfn >> 5u; \
    uint f4 = p.expertFfn >> 2u; \
    device const float4 *m4 = reinterpret_cast<device const float4 *>(mid); \
    device const uchar *d0 = Wd + ulong(e) * p.expBytes + ulong(row0) * p.rowBytes; \
    device const uchar *d1 = has_r1 ? (d0 + p.rowBytes) : d0; \
    for (uint b0 = 0u; b0 < nh; b0 += 4u) { \
        uint nb = min(4u, nh - b0); \
        uint ts0 = hit_ts[b0]; \
        uint ts1 = (nb > 1u) ? hit_ts[b0 + 1u] : ts0; \
        uint ts2 = (nb > 2u) ? hit_ts[b0 + 2u] : ts0; \
        uint ts3 = (nb > 3u) ? hit_ts[b0 + 3u] : ts0; \
        float acc0[4] = {0,0,0,0}, acc1[4] = {0,0,0,0}; \
        if (IS_IQ4) { \
            uint lane4 = lane & 3u; \
            for (uint k = lane >> 2u; k < kb; k += 8u) { \
                uint boff = k * 18u; \
                uint moff = 8u * k + lane4; \
                float4 a0 = m4[ulong(ts0)*f4 + moff], a1 = m4[ulong(ts0)*f4 + moff + 4u]; \
                float4 b_0 = m4[ulong(ts1)*f4 + moff], b_1 = m4[ulong(ts1)*f4 + moff + 4u]; \
                float4 c0 = m4[ulong(ts2)*f4 + moff], c1 = m4[ulong(ts2)*f4 + moff + 4u]; \
                float4 e0 = m4[ulong(ts3)*f4 + moff], e1 = m4[ulong(ts3)*f4 + moff + 4u]; \
                device const uchar *p0 = d0 + boff; \
                float sc0 = float(*reinterpret_cast<device const half *>(p0)); \
                uchar4 pk0 = *reinterpret_cast<device const packed_uchar4 *>(p0 + 2u + 4u * lane4); \
                float4 q00 = float4(KVALUES_IQ4NL_P[pk0.x&15u],KVALUES_IQ4NL_P[pk0.y&15u],KVALUES_IQ4NL_P[pk0.z&15u],KVALUES_IQ4NL_P[pk0.w&15u]) * sc0; \
                float4 q01 = float4(KVALUES_IQ4NL_P[pk0.x>>4u],KVALUES_IQ4NL_P[pk0.y>>4u],KVALUES_IQ4NL_P[pk0.z>>4u],KVALUES_IQ4NL_P[pk0.w>>4u]) * sc0; \
                acc0[0]+=dot(q00,a0)+dot(q01,a1); acc0[1]+=dot(q00,b_0)+dot(q01,b_1); \
                acc0[2]+=dot(q00,c0)+dot(q01,c1); acc0[3]+=dot(q00,e0)+dot(q01,e1); \
                device const uchar *p1 = d1 + boff; \
                float sc1 = float(*reinterpret_cast<device const half *>(p1)); \
                uchar4 pk1 = *reinterpret_cast<device const packed_uchar4 *>(p1 + 2u + 4u * lane4); \
                float4 q10 = float4(KVALUES_IQ4NL_P[pk1.x&15u],KVALUES_IQ4NL_P[pk1.y&15u],KVALUES_IQ4NL_P[pk1.z&15u],KVALUES_IQ4NL_P[pk1.w&15u]) * sc1; \
                float4 q11 = float4(KVALUES_IQ4NL_P[pk1.x>>4u],KVALUES_IQ4NL_P[pk1.y>>4u],KVALUES_IQ4NL_P[pk1.z>>4u],KVALUES_IQ4NL_P[pk1.w>>4u]) * sc1; \
                acc1[0]+=dot(q10,a0)+dot(q11,a1); acc1[1]+=dot(q10,b_0)+dot(q11,b_1); \
                acc1[2]+=dot(q10,c0)+dot(q11,c1); acc1[3]+=dot(q10,e0)+dot(q11,e1); \
            } \
        } else { \
            uint lane8 = lane & 7u; \
            for (uint k = lane >> 3u; k < kb; k += 4u) { \
                uint boff = k * 34u; \
                uint moff = 8u * k + lane8; \
                float4 a = m4[ulong(ts0)*f4 + moff], bv = m4[ulong(ts1)*f4 + moff]; \
                float4 cv = m4[ulong(ts2)*f4 + moff], dv = m4[ulong(ts3)*f4 + moff]; \
                float4 q0 = float4(*reinterpret_cast<device const packed_char4 *>(d0 + boff + 2u + 4u*lane8)) * float(*reinterpret_cast<device const half *>(d0 + boff)); \
                acc0[0]+=dot(q0,a); acc0[1]+=dot(q0,bv); acc0[2]+=dot(q0,cv); acc0[3]+=dot(q0,dv); \
                float4 q1 = float4(*reinterpret_cast<device const packed_char4 *>(d1 + boff + 2u + 4u*lane8)) * float(*reinterpret_cast<device const half *>(d1 + boff)); \
                acc1[0]+=dot(q1,a); acc1[1]+=dot(q1,bv); acc1[2]+=dot(q1,cv); acc1[3]+=dot(q1,dv); \
            } \
        } \
        for (uint bi = 0u; bi < nb; ++bi) { \
            float s0 = simd_sum(acc0[bi]), s1 = simd_sum(acc1[bi]); \
            if (lane == 0u) { \
                float w = hit_w[b0 + bi]; \
                ulong ob = ulong(hit_ts[b0 + bi]) * p.hidden + row0; \
                moe_down[ob] = w * s0; \
                if (has_r1) moe_down[ob + 1u] = w * s1; \
            } \
        } \
    } \
}

DEFINE_INK_DOWN_B(iq4nl, true)
DEFINE_INK_DOWN_B(q8_0, false)

// ---------------------------------------------------------------------------
// 9. Batched Stream Copy / Residual Add
// ---------------------------------------------------------------------------
struct InkStreamBParams {
    uint hidden, dstSlot, srcSlot, meta;
};

kernel void ink_stream_op_b(device float *streams [[buffer(0)]],
                            device const float *rhs [[buffer(1)]],
                            constant InkStreamBParams &p [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint idx = gid.x, t = gid.y;
    uint mode = p.meta & 0xffu;
    uint T = p.meta >> 8u;
    if (idx >= p.hidden || t >= T) return;
    ulong dst = (ulong(p.dstSlot) * T + t) * p.hidden + idx;
    if (mode == 0u) {
        streams[dst] = rhs[ulong(t) * p.hidden + idx];
    } else if (mode == 1u) {
        streams[dst] = streams[(ulong(p.srcSlot) * T + t) * p.hidden + idx];
    } else {
        streams[dst] = streams[(ulong(p.srcSlot) * T + t) * p.hidden + idx] + rhs[ulong(t) * p.hidden + idx];
    }
}
