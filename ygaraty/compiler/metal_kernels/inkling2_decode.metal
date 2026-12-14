#include <metal_stdlib>
using namespace metal;

constant char KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static float ink_group_sum128(float v, uint tid, threadgroup float *sums) {
    float part = simd_sum(v);
    if ((tid & 31u) == 0u) sums[tid >> 5u] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sums[0] + sums[1] + sums[2] + sums[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// ---------------------------------------------------------------------------
// 1. Q8_0 Embedding Lookup + RMSNorm -> streams[0]
// ---------------------------------------------------------------------------
struct InkEmbedParams {
    uint hidden, rowBytes;
    float eps;
    uint pad0;
};

kernel void ink_embed_q8_0(device const uint *ids [[buffer(0)]],
                           device const uchar *W [[buffer(1)]],
                           device const float *w_norm [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           constant InkEmbedParams &p [[buffer(4)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint tok = ids[0];
    device const uchar *row = W + ulong(tok) * p.rowBytes;
    threadgroup float sums[4];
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
    float inv = rsqrt(ink_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        out[i] = out[i] * inv * w_norm[i];
    }
}

// ---------------------------------------------------------------------------
// 2. Block Attention Residual Mix (attention over up to 8 stream slots)
// ---------------------------------------------------------------------------
struct InkMixParams {
    uint hidden, nSlots, nQueries;
    float eps;
    uint slots[8];
};

kernel void ink_mix(device const float *streams [[buffer(0)]],
                    device const float *query [[buffer(1)]],
                    device float *dst [[buffer(2)]],
                    constant InkMixParams &p [[buffer(3)]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[4];
    threadgroup float inv_rms[8];
    threadgroup float weights[4][8];

    float inv_sqrt_h = rsqrt(float(p.hidden));
    for (uint s = 0u; s < p.nSlots; ++s) {
        device const float *x = streams + ulong(p.slots[s]) * p.hidden;
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden; i += 128u) {
            float v = x[i];
            sq += v * v;
        }
        float inv = rsqrt(ink_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
        if (tid == 0u) inv_rms[s] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint q = 0u; q < p.nQueries; ++q) {
        device const float *qrow = query + ulong(q) * p.hidden;
        float max_s = -INFINITY;
        float sc[8];
        for (uint s = 0u; s < p.nSlots; ++s) {
            device const float *x = streams + ulong(p.slots[s]) * p.hidden;
            float acc = 0.0f;
            for (uint i = tid; i < p.hidden; i += 128u) {
                acc += x[i] * qrow[i];
            }
            float val = ink_group_sum128(acc, tid, sums) * inv_rms[s] * inv_sqrt_h;
            sc[s] = val;
            if (val > max_s) max_s = val;
        }
        if (tid == 0u) {
            float den = 0.0f;
            for (uint s = 0u; s < p.nSlots; ++s) {
                float e = exp(sc[s] - max_s);
                weights[q][s] = e;
                den += e;
            }
            for (uint s = 0u; s < p.nSlots; ++s) {
                weights[q][s] /= den;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float *out = dst + ulong(q) * p.hidden;
        for (uint i = tid; i < p.hidden; i += 128u) {
            float acc = 0.0f;
            for (uint s = 0u; s < p.nSlots; ++s) {
                acc += weights[q][s] * (streams[ulong(p.slots[s]) * p.hidden + i] * inv_rms[s]);
            }
            out[i] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Rank-R Loop Controller: down + gain/forget mix
// ---------------------------------------------------------------------------
struct InkCtrlParams {
    uint hidden, gateRank, xOff, mOff, outOff;
    float eps;
    uint pad0, pad1;
};

kernel void ink_ctrl_down(device const float *x_buf [[buffer(0)]],
                          device const float *m_buf [[buffer(1)]],
                          device const float *w_down [[buffer(2)]],
                          device float *g_out [[buffer(3)]],
                          constant InkCtrlParams &p [[buffer(4)]],
                          uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    if (r >= p.gateRank) return;
    device const float *x = x_buf + p.xOff;
    device const float *m = m_buf + p.mOff;
    device const float *wd = w_down + ulong(r) * (2u * p.hidden);
    threadgroup float sums[4];
    float sq_x = 0.0f, sq_m = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float vx = x[i], vm = m[i];
        sq_x += vx * vx;
        sq_m += vm * vm;
    }
    float inv_x = rsqrt(ink_group_sum128(sq_x, tid, sums) / float(p.hidden) + p.eps);
    float inv_m = rsqrt(ink_group_sum128(sq_m, tid, sums) / float(p.hidden) + p.eps);
    float acc = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        acc += (x[i] * inv_x) * wd[i] + (m[i] * inv_m) * wd[p.hidden + i];
    }
    float tot = ink_group_sum128(acc, tid, sums);
    if (tid == 0u) g_out[r] = tot;
}

kernel void ink_ctrl_mix(device const float *x_buf [[buffer(0)]],
                         device const float *m_buf [[buffer(1)]],
                         device const float *w_gain [[buffer(2)]],
                         device const float *w_forget [[buffer(3)]],
                         device const float *g_in [[buffer(4)]],
                         device float *out_buf [[buffer(5)]],
                         constant InkCtrlParams &p [[buffer(6)]],
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= p.hidden) return;
    device const float *wg = w_gain + ulong(idx) * p.gateRank;
    device const float *wf = w_forget + ulong(idx) * p.gateRank;
    float sg = 0.0f, sf = 0.0f;
    for (uint r = 0u; r < p.gateRank; ++r) {
        float gv = g_in[r];
        sg += wg[r] * gv;
        sf += wf[r] * gv;
    }
    float vx = x_buf[p.xOff + idx];
    float vm = m_buf[p.mOff + idx];
    out_buf[p.outOff + idx] = vx - tanh(sf) * vx + tanh(sg) * vm;
}

// ---------------------------------------------------------------------------
// 4. Offset RMSNorm
// ---------------------------------------------------------------------------
struct InkNormParams {
    uint hidden, srcOff, dstOff;
    float eps;
};

kernel void ink_rms_norm(device const float *src [[buffer(0)]],
                         device const float *w [[buffer(1)]],
                         device float *dst [[buffer(2)]],
                         constant InkNormParams &p [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    device const float *x = src + p.srcOff;
    device float *y = dst + p.dstOff;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrt(ink_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        y[i] = x[i] * inv * w[i];
    }
}

struct InkNorm3Params {
    uint hidden, srcOff0, srcOff1, srcOff2;
    float eps;
    uint pad0, pad1, pad2;
};

kernel void ink_rms_norm3(device const float *src [[buffer(0)]],
                          device const float *w0 [[buffer(1)]],
                          device const float *w1 [[buffer(2)]],
                          device const float *w2 [[buffer(3)]],
                          device float *dst [[buffer(4)]],
                          constant InkNorm3Params &p [[buffer(5)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint soff = (tg == 0u) ? p.srcOff0 : ((tg == 1u) ? p.srcOff1 : p.srcOff2);
    device const float *w = (tg == 0u) ? w0 : ((tg == 1u) ? w1 : w2);
    device const float *x = src + soff;
    device float *y = dst + tg * p.hidden;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrt(ink_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        y[i] = x[i] * inv * w[i];
    }
}

struct InkMixNormParams {
    uint hidden, nSlots, dstOff;
    float eps;
    uint slots[8];
};

kernel void ink_mix_norm(device const float *streams [[buffer(0)]],
                         device const float *query [[buffer(1)]],
                         device const float *w_norm [[buffer(2)]],
                         device float *dst [[buffer(3)]],
                         constant InkMixNormParams &p [[buffer(4)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[4];
    threadgroup float sh_inv_rms[8];
    threadgroup float sh_weights[8];
    float inv_sqrt_h = rsqrt(float(p.hidden));

    for (uint s = 0u; s < p.nSlots; ++s) {
        device const float *st = streams + ulong(p.slots[s]) * p.hidden;
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden; i += 128u) {
            float v = st[i];
            sq += v * v;
        }
        float inv = rsqrt(ink_group_sum128(sq, tid, sums) / float(p.hidden) + 1e-6f);
        if (tid == 0u) sh_inv_rms[s] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_s = -INFINITY;
    float sc[8];
    for (uint s = 0u; s < p.nSlots; ++s) {
        device const float *st = streams + ulong(p.slots[s]) * p.hidden;
        float acc = 0.0f;
        for (uint i = tid; i < p.hidden; i += 128u) {
            acc += st[i] * query[i];
        }
        float val = ink_group_sum128(acc, tid, sums) * sh_inv_rms[s] * inv_sqrt_h;
        sc[s] = val;
        if (val > max_s) max_s = val;
    }
    if (tid == 0u) {
        float den = 0.0f;
        for (uint s = 0u; s < p.nSlots; ++s) {
            float e = exp(sc[s] - max_s);
            sh_weights[s] = e;
            den += e;
        }
        for (uint s = 0u; s < p.nSlots; ++s) {
            sh_weights[s] /= den;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out = dst + p.dstOff;
    float sq_o = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.nSlots; ++s) {
            acc += sh_weights[s] * (streams[ulong(p.slots[s]) * p.hidden + i] * sh_inv_rms[s]);
        }
        out[i] = acc;
        sq_o += acc * acc;
    }
    float inv_o = rsqrt(ink_group_sum128(sq_o, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        out[i] = out[i] * inv_o * w_norm[i];
    }
}

struct InkCtrl3Params {
    uint hidden, gateRank, xOff0, xOff1;
    uint xOff2;
    float eps;
    uint pad0, pad1;
};

kernel void ink_ctrl_down3(device const float *x_buf [[buffer(0)]],
                           device const float *m_buf [[buffer(1)]],
                           device const float *wd0 [[buffer(2)]],
                           device const float *wd1 [[buffer(3)]],
                           device const float *wd2 [[buffer(4)]],
                           device float *g_out [[buffer(5)]],
                           constant InkCtrl3Params &p [[buffer(6)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    uint r = tg.x;
    uint j = tg.y;
    if (r >= p.gateRank || j >= 3u) return;
    uint xOff = (j == 0u) ? p.xOff0 : ((j == 1u) ? p.xOff1 : p.xOff2);
    uint mOff = j * p.hidden;
    device const float *w_down = (j == 0u) ? wd0 : ((j == 1u) ? wd1 : wd2);
    device const float *x = x_buf + xOff;
    device const float *m = m_buf + mOff;
    device const float *wd = w_down + ulong(r) * (2u * p.hidden);
    threadgroup float sums[4];
    float sq_x = 0.0f, sq_m = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float vx = x[i], vm = m[i];
        sq_x += vx * vx;
        sq_m += vm * vm;
    }
    float inv_x = rsqrt(ink_group_sum128(sq_x, tid, sums) / float(p.hidden) + p.eps);
    float inv_m = rsqrt(ink_group_sum128(sq_m, tid, sums) / float(p.hidden) + p.eps);
    float acc = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        acc += (x[i] * inv_x) * wd[i] + (m[i] * inv_m) * wd[p.hidden + i];
    }
    float tot = ink_group_sum128(acc, tid, sums);
    if (tid == 0u) g_out[j * p.gateRank + r] = tot;
}

kernel void ink_ctrl_mix3(device const float *x_buf [[buffer(0)]],
                          device const float *m_buf [[buffer(1)]],
                          device const float *wg0 [[buffer(2)]],
                          device const float *wf0 [[buffer(3)]],
                          device const float *wg1 [[buffer(4)]],
                          device const float *wf1 [[buffer(5)]],
                          device const float *wg2 [[buffer(6)]],
                          device const float *wf2 [[buffer(7)]],
                          device const float *g_in [[buffer(8)]],
                          device float *out_buf [[buffer(9)]],
                          constant InkCtrl3Params &p [[buffer(10)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint idx = gid.x;
    uint j = gid.y;
    if (idx >= p.hidden || j >= 3u) return;
    uint xOff = (j == 0u) ? p.xOff0 : ((j == 1u) ? p.xOff1 : p.xOff2);
    uint mOff = j * p.hidden;
    device const float *wg_base = (j == 0u) ? wg0 : ((j == 1u) ? wg1 : wg2);
    device const float *wf_base = (j == 0u) ? wf0 : ((j == 1u) ? wf1 : wf2);
    device const float *wg = wg_base + ulong(idx) * p.gateRank;
    device const float *wf = wf_base + ulong(idx) * p.gateRank;
    device const float *g = g_in + j * p.gateRank;
    float sg = 0.0f, sf = 0.0f;
    for (uint r = 0u; r < p.gateRank; ++r) {
        float gv = g[r];
        sg += wg[r] * gv;
        sf += wf[r] * gv;
    }
    float vx = x_buf[xOff + idx];
    float vm = m_buf[mOff + idx];
    out_buf[j * p.hidden + idx] = vx - tanh(sf) * vx + tanh(sg) * vm;
}

// ---------------------------------------------------------------------------
// 5. Causal Depthwise Conv Step (static + optional dynamic per-head taps)
// ---------------------------------------------------------------------------
struct InkConvParams {
    uint channels, K, heads, hasDyn;
    uint pad0, pad1, pad2, pad3;
};

kernel void ink_conv_step(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device const float *dyn [[buffer(2)]],
                          device float *hist [[buffer(3)]],
                          device float *out [[buffer(4)]],
                          constant InkConvParams &p [[buffer(5)]],
                          uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    uint K = p.K;
    uint C = p.channels;
    float cur = x[c];
    float acc = cur * w[ulong(c) * K + (K - 1u)];
    for (uint k = 0u; k + 1u < K; ++k) {
        acc += hist[ulong(k) * C + c] * w[ulong(c) * K + k];
    }
    if (p.hasDyn != 0u) {
        uint head = c / (C / p.heads);
        acc += cur * dyn[head * K];
        for (uint lag = 1u; lag < K; ++lag) {
            acc += hist[ulong(K - 1u - lag) * C + c] * dyn[head * K + lag];
        }
    }
    float scale = rsqrt(float((p.hasDyn != 0u ? 2u : 1u) * K + 1u));
    out[c] = (cur + acc) * scale;
    for (uint k = 0u; k + 2u < K; ++k) {
        hist[ulong(k) * C + c] = hist[ulong(k + 1u) * C + c];
    }
    if (K > 1u) {
        hist[ulong(K - 2u) * C + c] = cur;
    }
}

kernel void ink_kv_conv_step(device const float *k_raw [[buffer(0)]],
                             device const float *v_raw [[buffer(1)]],
                             device const float *wk [[buffer(2)]],
                             device const float *wv [[buffer(3)]],
                             device const float *dyn_k [[buffer(4)]],
                             device const float *dyn_v [[buffer(5)]],
                             device float *hist_kv [[buffer(6)]],
                             device float *k_buf [[buffer(7)]],
                             device float *v_buf [[buffer(8)]],
                             constant InkConvParams &p [[buffer(9)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint is_v = gid.y;
    if (c >= p.channels || is_v >= 2u) return;
    uint K = p.K;
    uint C = p.channels;
    device const float *x = (is_v == 0u) ? k_raw : v_raw;
    device const float *w = (is_v == 0u) ? wk : wv;
    device const float *dyn = (is_v == 0u) ? dyn_k : dyn_v;
    device float *hist = hist_kv + is_v * max(K - 1u, 1u) * C;
    device float *out = (is_v == 0u) ? k_buf : v_buf;
    float cur = x[c];
    float acc = cur * w[ulong(c) * K + (K - 1u)];
    for (uint k = 0u; k + 1u < K; ++k) {
        acc += hist[ulong(k) * C + c] * w[ulong(c) * K + k];
    }
    if (p.hasDyn != 0u) {
        uint head = c / (C / p.heads);
        acc += cur * dyn[head * K];
        for (uint lag = 1u; lag < K; ++lag) {
            acc += hist[ulong(K - 1u - lag) * C + c] * dyn[head * K + lag];
        }
    }
    float scale = rsqrt(float((p.hasDyn != 0u ? 2u : 1u) * K + 1u));
    out[c] = (cur + acc) * scale;
    for (uint k = 0u; k + 2u < K; ++k) {
        hist[ulong(k) * C + c] = hist[ulong(k + 1u) * C + c];
    }
    if (K > 1u) {
        hist[ulong(K - 2u) * C + c] = cur;
    }
}

struct InkPostConvStreamParams {
    uint channels, K, dstSlot, srcSlot;
    uint mode, pad0, pad1, pad2;
};

kernel void ink_post_conv_stream(device const float *x [[buffer(0)]],
                                 device const float *w [[buffer(1)]],
                                 device float *hist [[buffer(2)]],
                                 device float *streams [[buffer(3)]],
                                 constant InkPostConvStreamParams &p [[buffer(4)]],
                                 uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    uint K = p.K;
    uint C = p.channels;
    float cur = x[c];
    float acc = cur * w[ulong(c) * K + (K - 1u)];
    for (uint k = 0u; k + 1u < K; ++k) {
        acc += hist[ulong(k) * C + c] * w[ulong(c) * K + k];
    }
    float val = (cur + acc) * rsqrt(float(K + 1u));
    for (uint k = 0u; k + 2u < K; ++k) {
        hist[ulong(k) * C + c] = hist[ulong(k + 1u) * C + c];
    }
    if (K > 1u) {
        hist[ulong(K - 2u) * C + c] = cur;
    }
    ulong dst = ulong(p.dstSlot) * C + c;
    if (p.mode == 0u) {
        streams[dst] = val;
    } else {
        streams[dst] = streams[ulong(p.srcSlot) * C + c] + val;
    }
}

// ---------------------------------------------------------------------------
// 6. Q/K/R L2 Clip + log_scale + V RMSNorm + FP16 KV Cache Write
// ---------------------------------------------------------------------------
struct InkQkvParams {
    uint heads, kvHeads, headDim, relDim;
    uint pos, capacity, sliding, logFloor;
    float qkClip, relClip, logAlpha, eps;
};

kernel void ink_qkv_prep(device float *q_buf [[buffer(0)]],
                         device const float *k_buf [[buffer(1)]],
                         device const float *v_buf [[buffer(2)]],
                         device float *r_buf [[buffer(3)]],
                         device const float *q_clip [[buffer(4)]],
                         device const float *r_clip [[buffer(5)]],
                         device half *kv_cache [[buffer(6)]],
                         constant InkQkvParams &p [[buffer(7)]],
                         uint g [[threadgroup_position_in_grid]],
                         uint j [[thread_index_in_threadgroup]]) {
    threadgroup float sums[4];
    float tau = (p.sliding != 0u) ? 1.0f
        : (1.0f + p.logAlpha * log(max(1.0f, float(p.pos + 1u) / float(p.logFloor))));
    uint kv_stride = p.kvHeads * p.headDim;

    if (g < p.heads) {
        uint h = g;
        float v = (j < p.headDim) ? (q_buf[h * p.headDim + j] * q_clip[h * p.headDim + j]) : 0.0f;
        float norm = sqrt(ink_group_sum128(v * v, j, sums)) + 1e-6f;
        float sc = min(1.0f, p.qkClip / norm) * tau;
        if (j < p.headDim) q_buf[h * p.headDim + j] = v * sc;
    } else if (g < p.heads + p.kvHeads) {
        uint kh = g - p.heads;
        float v = (j < p.headDim) ? k_buf[kh * p.headDim + j] : 0.0f;
        float norm = sqrt(ink_group_sum128(v * v, j, sums)) + 1e-6f;
        float sc = min(1.0f, p.qkClip / norm);
        if (j < p.headDim) {
            kv_cache[ulong(p.pos) * kv_stride + kh * p.headDim + j] = half(v * sc);
        }
    } else if (g < p.heads + 2u * p.kvHeads) {
        uint vh = g - p.heads - p.kvHeads;
        float v = (j < p.headDim) ? v_buf[vh * p.headDim + j] : 0.0f;
        float inv = rsqrt(ink_group_sum128(v * v, j, sums) / float(p.headDim) + p.eps);
        if (j < p.headDim) {
            kv_cache[ulong(p.capacity + p.pos) * kv_stride + vh * p.headDim + j] = half(v * inv);
        }
    } else {
        uint h = g - p.heads - 2u * p.kvHeads;
        if (h >= p.heads) return;
        float v = (j < p.relDim) ? (r_buf[h * p.relDim + j] * r_clip[h * p.relDim + j]) : 0.0f;
        float norm = sqrt(ink_group_sum128(v * v, j, sums)) + 1e-6f;
        float sc = min(1.0f, p.relClip / norm) * tau;
        if (j < p.relDim) r_buf[h * p.relDim + j] = v * sc;
    }
}

// ---------------------------------------------------------------------------
// 7. Relative Position Distance Bias Table (minus per-head sink)
// ---------------------------------------------------------------------------
struct InkRelTableParams {
    uint heads, relDim, extent, pad0;
};

kernel void ink_rel_table(device const float *r_buf [[buffer(0)]],
                          device const float *rel_bias [[buffer(1)]],
                          device const float *sinks [[buffer(2)]],
                          device float *table_out [[buffer(3)]],
                          constant InkRelTableParams &p [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint h = gid.y;
    if (h >= p.heads || d > p.extent) return;
    float s = -sinks[h];
    if (d < p.extent) {
        device const float *r = r_buf + h * p.relDim;
        device const float *b = rel_bias + d * p.relDim;
        for (uint i = 0u; i < p.relDim; ++i) {
            s += r[i] * b[i];
        }
    }
    table_out[ulong(h) * (p.extent + 1u) + d] = s;
}

// ---------------------------------------------------------------------------
// 8. Tiled GQA Attention with Distance Bias + Sliding Window + Zero Sink Logit
// ---------------------------------------------------------------------------
struct InkAttnParams {
    uint heads, kvHeads, dim, pos;
    uint window, extent, capacity, tile;
};

kernel void ink_attention_tile(device const float *q_buf [[buffer(0)]],
                               device const half *kv [[buffer(1)]],
                               device const float *table [[buffer(2)]],
                               device float *partial [[buffer(3)]],
                               constant InkAttnParams &p [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint start = group.x * p.tile;
    uint min_pos = (p.window > 0u && p.pos + 1u > p.window) ? (p.pos + 1u - p.window) : 0u;
    uint s = max(start, min_pos);
    uint end = min(start + p.tile, p.pos + 1u);
    if (s >= end) return;

    uint head = group.y;
    uint kid = head / (p.heads / p.kvHeads);
    uint stride = p.kvHeads * p.dim;
    uint slots = (p.capacity + p.tile - 1u) / p.tile;
    device const float *tb = table + ulong(head) * (p.extent + 1u);
    float inv_sqrt_d = rsqrt(float(p.dim));
    ulong v_off4 = (ulong(p.capacity) * stride) / 4u;
    uint vec4_per_head = p.dim >> 2u;

    device const float4 *q = reinterpret_cast<device const float4 *>(q_buf + head * p.dim);
    float4 qa = (lane < vec4_per_head) ? q[lane] : float4(0.0f);
    float4 va = float4(0.0f);
    float high = -INFINITY, den = 0.0f;

    for (uint t = s; t < end; ++t) {
        device const half4 *k = reinterpret_cast<device const half4 *>(kv + ulong(t) * stride + kid * p.dim);
        device const half4 *v = k + v_off4;
        float4 ka = (lane < vec4_per_head) ? float4(k[lane]) : float4(0.0f);
        float4 v0 = (lane < vec4_per_head) ? float4(v[lane]) : float4(0.0f);
        uint dist = p.pos - t;
        float bias = tb[min(dist, p.extent)];
        float score = simd_sum(dot(qa, ka)) * inv_sqrt_d + bias;
        float next = max(high, score), prev = exp(high - next), w = exp(score - next);
        va = va * prev + w * v0;
        den = den * prev + w;
        high = next;
    }

    device float *row = partial + ulong(head * slots + group.x) * (p.dim + 4u);
    if (lane < vec4_per_head) {
        reinterpret_cast<device float4 *>(row)[lane] = va / den;
    }
    if (lane == 0u) row[p.dim] = high + log(den);
}

kernel void ink_attention_merge(device const float *partial [[buffer(0)]],
                                device const float *gate_buf [[buffer(1)]],
                                device float *out [[buffer(2)]],
                                constant InkAttnParams &p [[buffer(3)]],
                                uint head [[threadgroup_position_in_grid]],
                                uint j [[thread_index_in_threadgroup]]) {
    if (j >= p.dim) return;
    uint slots = (p.capacity + p.tile - 1u) / p.tile;
    uint min_pos = (p.window > 0u && p.pos + 1u > p.window) ? (p.pos + 1u - p.window) : 0u;
    uint first_tile = min_pos / p.tile;
    uint last_tile = p.pos / p.tile;
    device const float *row = partial + ulong(head * slots + first_tile) * (p.dim + 4u);
    // Include the zero sink logit: exp(0) in the softmax denominator with zero value.
    float high = 0.0f, den = 1.0f, acc = 0.0f;
    for (uint t = first_tile; t <= last_tile; ++t, row += p.dim + 4u) {
        float score = row[p.dim];
        float next = max(high, score);
        float prev = exp(high - next), w = exp(score - next);
        acc = acc * prev + w * row[j];
        den = den * prev + w;
        high = next;
    }
    uint oidx = head * p.dim + j;
    float g = gate_buf[oidx];
    out[oidx] = (acc / den) / (1.0f + exp(-g));
}

// ---------------------------------------------------------------------------
// 9. Sigmoid Output Gate Multiply
// ---------------------------------------------------------------------------
struct InkGateParams {
    uint n, pad0, pad1, pad2;
};

kernel void ink_gate_mul(device float *o_buf [[buffer(0)]],
                         device const float *gate_buf [[buffer(1)]],
                         constant InkGateParams &p [[buffer(2)]],
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n) return;
    float g = gate_buf[idx];
    o_buf[idx] *= 1.0f / (1.0f + exp(-g));
}

// ---------------------------------------------------------------------------
// 10. Inkling-2 MoE Router: sigmoid(x @ W^T) + bias -> top-K renorm * scale
// ---------------------------------------------------------------------------
struct InkRouterParams {
    uint hidden, experts, topK, hasBias;
    float expertScale;
    uint pad0, pad1, pad2;
};

kernel void ink_router_topk(device const float *x [[buffer(0)]],
                            device const float *w_router [[buffer(1)]],
                            device const float *exp_bias [[buffer(2)]],
                            device uint *top_ids [[buffer(3)]],
                            device float *top_weights [[buffer(4)]],
                            constant InkRouterParams &p [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_prob[256];
    threadgroup float sh_sel[256];
    uint simd = tid >> 5u;
    uint lane = tid & 31u;

    for (uint e = simd; e < p.experts; e += 4u) {
        device const float *rw = w_router + ulong(e) * p.hidden;
        float acc = 0.0f;
        for (uint i = lane; i < p.hidden; i += 32u) {
            acc += rw[i] * x[i];
        }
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
                if (sv > my_s) {
                    my_s = sv;
                    my_e = e;
                }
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
            for (uint s = 0u; s < k_lim; ++s) {
                top_ids[s] = chosen_e[s];
                top_weights[s] = chosen_w[s] * inv_w;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Inkling-2 MoE Fused Gate+Up + SiTU Activation (IQ4_NL and Q8_0)
//     Vectorized 4-stream interleaved DRAM MLP with 32-bit coalesced loads
// ---------------------------------------------------------------------------
struct InkMoeParams {
    uint hidden, expertFfn, topK, rowBytes;
    uint expBytes;
    float beta, linBeta;
    uint pad0;
};

static inline float iq4nl_dot4(device const uchar *b, uint lane4, float4 v0, float4 v1) {
    float d = float(*reinterpret_cast<device const half *>(b));
    uchar4 pk = *reinterpret_cast<device const packed_uchar4 *>(b + 2u + 4u * lane4);
    float4 q0 = float4(KVALUES_IQ4NL[pk.x & 15u], KVALUES_IQ4NL[pk.y & 15u],
                       KVALUES_IQ4NL[pk.z & 15u], KVALUES_IQ4NL[pk.w & 15u]);
    float4 q1 = float4(KVALUES_IQ4NL[pk.x >> 4u], KVALUES_IQ4NL[pk.y >> 4u],
                       KVALUES_IQ4NL[pk.z >> 4u], KVALUES_IQ4NL[pk.w >> 4u]);
    return d * (dot(q0, v0) + dot(q1, v1));
}

static inline float q8_0_dot4(device const uchar *b, uint lane8, float4 v) {
    float d = float(*reinterpret_cast<device const half *>(b));
    char4 q = *reinterpret_cast<device const packed_char4 *>(b + 2u + 4u * lane8);
    return d * dot(float4(q), v);
}

kernel void ink_fgu_iq4nl(device const uchar *Wgu [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device const uint *top_ids [[buffer(2)]],
                          device float *mid [[buffer(3)]],
                          constant InkMoeParams &p [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = tg.x * 8u + simd * 2u;
    if (row0 >= p.expertFfn) return;
    bool has_r1 = (row0 + 1u) < p.expertFfn;
    uint slot = tg.y;
    uint e = top_ids[slot];
    uint kb = p.hidden >> 5u;
    uint lane4 = lane & 3u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device const uchar *ebase = Wgu + ulong(e) * p.expBytes;
    device const uchar *g0 = ebase + ulong(row0) * p.rowBytes;
    device const uchar *g1 = has_r1 ? (g0 + p.rowBytes) : g0;
    device const uchar *u0 = ebase + ulong(p.expertFfn + row0) * p.rowBytes;
    device const uchar *u1 = has_r1 ? (u0 + p.rowBytes) : u0;
    float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
    for (uint k = lane >> 2u; k < kb; k += 8u) {
        float4 v0 = x4[8u * k + lane4];
        float4 v1 = x4[8u * k + 4u + lane4];
        uint boff = k * 18u;
        sg0 += iq4nl_dot4(g0 + boff, lane4, v0, v1);
        sg1 += iq4nl_dot4(g1 + boff, lane4, v0, v1);
        su0 += iq4nl_dot4(u0 + boff, lane4, v0, v1);
        su1 += iq4nl_dot4(u1 + boff, lane4, v0, v1);
    }
    sg0 = simd_sum(sg0);
    sg1 = simd_sum(sg1);
    su0 = simd_sum(su0);
    su1 = simd_sum(su1);
    if (lane == 0u) {
        ulong mbase = ulong(slot) * p.expertFfn + row0;
        float sig0 = 1.0f / (1.0f + exp(-sg0));
        mid[mbase] = (p.beta * tanh(sg0 / p.beta)) * sig0 * (p.linBeta * tanh(su0 / p.linBeta));
        if (has_r1) {
            float sig1 = 1.0f / (1.0f + exp(-sg1));
            mid[mbase + 1u] = (p.beta * tanh(sg1 / p.beta)) * sig1 * (p.linBeta * tanh(su1 / p.linBeta));
        }
    }
}

kernel void ink_fgu_q8_0(device const uchar *Wgu [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device const uint *top_ids [[buffer(2)]],
                         device float *mid [[buffer(3)]],
                         constant InkMoeParams &p [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = tg.x * 8u + simd * 2u;
    if (row0 >= p.expertFfn) return;
    bool has_r1 = (row0 + 1u) < p.expertFfn;
    uint slot = tg.y;
    uint e = top_ids[slot];
    uint kb = p.hidden >> 5u;
    uint lane8 = lane & 7u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    device const uchar *ebase = Wgu + ulong(e) * p.expBytes;
    device const uchar *g0 = ebase + ulong(row0) * p.rowBytes;
    device const uchar *g1 = has_r1 ? (g0 + p.rowBytes) : g0;
    device const uchar *u0 = ebase + ulong(p.expertFfn + row0) * p.rowBytes;
    device const uchar *u1 = has_r1 ? (u0 + p.rowBytes) : u0;
    float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
    for (uint k = lane >> 3u; k < kb; k += 4u) {
        float4 v = x4[8u * k + lane8];
        uint boff = k * 34u;
        sg0 += q8_0_dot4(g0 + boff, lane8, v);
        sg1 += q8_0_dot4(g1 + boff, lane8, v);
        su0 += q8_0_dot4(u0 + boff, lane8, v);
        su1 += q8_0_dot4(u1 + boff, lane8, v);
    }
    sg0 = simd_sum(sg0);
    sg1 = simd_sum(sg1);
    su0 = simd_sum(su0);
    su1 = simd_sum(su1);
    if (lane == 0u) {
        ulong mbase = ulong(slot) * p.expertFfn + row0;
        float sig0 = 1.0f / (1.0f + exp(-sg0));
        mid[mbase] = (p.beta * tanh(sg0 / p.beta)) * sig0 * (p.linBeta * tanh(su0 / p.linBeta));
        if (has_r1) {
            float sig1 = 1.0f / (1.0f + exp(-sg1));
            mid[mbase + 1u] = (p.beta * tanh(sg1 / p.beta)) * sig1 * (p.linBeta * tanh(su1 / p.linBeta));
        }
    }
}

kernel void ink_down_iq4nl(device const uchar *Wd [[buffer(0)]],
                           device const float *mid [[buffer(1)]],
                           device const uint *top_ids [[buffer(2)]],
                           device const float *top_weights [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           constant InkMoeParams &p [[buffer(5)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = tg * 8u + simd * 2u;
    if (row0 >= p.hidden) return;
    bool has_r1 = (row0 + 1u) < p.hidden;
    uint kb = p.expertFfn >> 5u;
    uint lane4 = lane & 3u;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint slot = 0u; slot < p.topK; ++slot) {
        uint e = top_ids[slot];
        float w = top_weights[slot];
        device const float4 *m4 = reinterpret_cast<device const float4 *>(mid + ulong(slot) * p.expertFfn);
        device const uchar *d0 = Wd + ulong(e) * p.expBytes + ulong(row0) * p.rowBytes;
        device const uchar *d1 = has_r1 ? (d0 + p.rowBytes) : d0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint k = lane >> 2u; k < kb; k += 8u) {
            float4 v0 = m4[8u * k + lane4];
            float4 v1 = m4[8u * k + 4u + lane4];
            uint boff = k * 18u;
            acc0 += iq4nl_dot4(d0 + boff, lane4, v0, v1);
            acc1 += iq4nl_dot4(d1 + boff, lane4, v0, v1);
        }
        tot0 += w * acc0;
        tot1 += w * acc1;
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0u) {
        out[row0] = tot0;
        if (has_r1) out[row0 + 1u] = tot1;
    }
}

kernel void ink_down_q8_0(device const uchar *Wd [[buffer(0)]],
                          device const float *mid [[buffer(1)]],
                          device const uint *top_ids [[buffer(2)]],
                          device const float *top_weights [[buffer(3)]],
                          device float *out [[buffer(4)]],
                          constant InkMoeParams &p [[buffer(5)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = tg * 8u + simd * 2u;
    if (row0 >= p.hidden) return;
    bool has_r1 = (row0 + 1u) < p.hidden;
    uint kb = p.expertFfn >> 5u;
    uint lane8 = lane & 7u;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint slot = 0u; slot < p.topK; ++slot) {
        uint e = top_ids[slot];
        float w = top_weights[slot];
        device const float4 *m4 = reinterpret_cast<device const float4 *>(mid + ulong(slot) * p.expertFfn);
        device const uchar *d0 = Wd + ulong(e) * p.expBytes + ulong(row0) * p.rowBytes;
        device const uchar *d1 = has_r1 ? (d0 + p.rowBytes) : d0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint k = lane >> 3u; k < kb; k += 4u) {
            float4 v = m4[8u * k + lane8];
            uint boff = k * 34u;
            acc0 += q8_0_dot4(d0 + boff, lane8, v);
            acc1 += q8_0_dot4(d1 + boff, lane8, v);
        }
        tot0 += w * acc0;
        tot1 += w * acc1;
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0u) {
        out[row0] = tot0;
        if (has_r1) out[row0 + 1u] = tot1;
    }
}

// ---------------------------------------------------------------------------
// 12. Stream Copy / Residual Add & Final Logit Softcap
// ---------------------------------------------------------------------------
struct InkStreamParams {
    uint hidden, dstSlot, srcSlot, mode;
};

kernel void ink_stream_op(device float *streams [[buffer(0)]],
                          device const float *rhs [[buffer(1)]],
                          constant InkStreamParams &p [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    if (idx >= p.hidden) return;
    ulong dst = ulong(p.dstSlot) * p.hidden + idx;
    if (p.mode == 0u) {
        streams[dst] = rhs[idx];
    } else if (p.mode == 1u) {
        streams[dst] = streams[ulong(p.srcSlot) * p.hidden + idx];
    } else {
        streams[dst] = streams[ulong(p.srcSlot) * p.hidden + idx] + rhs[idx];
    }
}

struct InkSoftcapParams {
    uint vocab, vocabUnpadded;
    float cap;
    uint pad0;
};

kernel void ink_softcap(device float *logits [[buffer(0)]],
                        constant InkSoftcapParams &p [[buffer(1)]],
                        uint idx [[thread_position_in_grid]]) {
    if (idx >= p.vocab) return;
    if (idx >= p.vocabUnpadded) {
        logits[idx] = -3.402823e38f;
    } else if (p.cap > 0.0f) {
        logits[idx] = p.cap * tanh(logits[idx] / p.cap);
    }
}

struct InkDenseGemvParams {
    uint rows, cols, rowBytes, tokens;
    uint pad0, pad1, pad2, pad3;
};

kernel void ink_dense_gemv_iq4nl(device const uchar *W [[buffer(0)]],
                                 device const float *x [[buffer(1)]],
                                 device float *y [[buffer(2)]],
                                 constant InkDenseGemvParams &p [[buffer(3)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg.x * 4u + simd;
    uint t = tg.y;
    if (row >= p.rows || t >= p.tokens) return;
    uint kb = p.cols >> 5u;
    uint lane4 = lane & 3u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * p.cols);
    device const uchar *wrow = W + ulong(row) * p.rowBytes;
    float acc = 0.0f;
    for (uint k = lane >> 2u; k < kb; k += 8u) {
        float4 v0 = x4[8u * k + lane4];
        float4 v1 = x4[8u * k + 4u + lane4];
        acc += iq4nl_dot4(wrow + k * 18u, lane4, v0, v1);
    }
    float v = simd_sum(acc);
    if (lane == 0u) y[ulong(t) * p.rows + row] = v;
}

kernel void ink_dense_gemv_q8_0(device const uchar *W [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device float *y [[buffer(2)]],
                                constant InkDenseGemvParams &p [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint row0 = tg.x * 8u + simd * 2u;
    uint t = tg.y;
    if (row0 >= p.rows || t >= p.tokens) return;
    bool has_r1 = (row0 + 1u) < p.rows;
    uint kb = p.cols >> 5u;
    uint lane8 = lane & 7u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(t) * p.cols);
    device const uchar *w0 = W + ulong(row0) * p.rowBytes;
    device const uchar *w1 = has_r1 ? (w0 + p.rowBytes) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane >> 3u; k < kb; k += 4u) {
        float4 v = x4[8u * k + lane8];
        uint boff = k * 34u;
        acc0 += q8_0_dot4(w0 + boff, lane8, v);
        acc1 += q8_0_dot4(w1 + boff, lane8, v);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        ulong ybase = ulong(t) * p.rows + row0;
        y[ybase] = acc0;
        if (has_r1) y[ybase + 1u] = acc1;
    }
}

// ---------------------------------------------------------------------------
// 13. Fused 3-Matrix Q8_0 Projection (e.g. Q+R+Gate or K+V+Sinks)
// ---------------------------------------------------------------------------
struct InkProj3Params {
    uint cols, rowBytes, rows0, rows1;
    uint rows2, xOff0, xOff1, xOff2;
};

kernel void ink_proj3_q8_0(device const uchar *W0 [[buffer(0)]],
                           device const uchar *W1 [[buffer(1)]],
                           device const uchar *W2 [[buffer(2)]],
                           device const float *x [[buffer(3)]],
                           device float *y0 [[buffer(4)]],
                           device float *y1 [[buffer(5)]],
                           device float *y2 [[buffer(6)]],
                           constant InkProj3Params &p [[buffer(7)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint g_row = tg * 8u + simd * 2u;
    uint total = p.rows0 + p.rows1 + p.rows2;
    if (g_row >= total) return;
    device const uchar *W;
    device float *Y;
    uint r, m_rows, x_off;
    if (g_row < p.rows0) {
        W = W0; Y = y0; r = g_row; m_rows = p.rows0; x_off = p.xOff0;
    } else if (g_row < p.rows0 + p.rows1) {
        W = W1; Y = y1; r = g_row - p.rows0; m_rows = p.rows1; x_off = p.xOff1;
    } else {
        W = W2; Y = y2; r = g_row - p.rows0 - p.rows1; m_rows = p.rows2; x_off = p.xOff2;
    }
    bool has_r1 = (r + 1u) < m_rows;
    uint kb = p.cols >> 5u;
    uint lane8 = lane & 7u;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + x_off);
    device const uchar *w0 = W + ulong(r) * p.rowBytes;
    device const uchar *w1 = has_r1 ? (w0 + p.rowBytes) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane >> 3u; k < kb; k += 4u) {
        float4 v = x4[8u * k + lane8];
        uint boff = k * 34u;
        acc0 += q8_0_dot4(w0 + boff, lane8, v);
        acc1 += q8_0_dot4(w1 + boff, lane8, v);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[r] = acc0;
        if (has_r1) Y[r + 1u] = acc1;
    }
}
