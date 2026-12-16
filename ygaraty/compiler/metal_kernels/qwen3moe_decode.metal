#include <metal_stdlib>
using namespace metal;

static float moe_group_sum128(float v, uint lane_in_tg, threadgroup float *sums) {
    float part = simd_sum(v);
    if ((lane_in_tg & 31u) == 0u) sums[lane_in_tg >> 5u] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sums[0] + sums[1] + sums[2] + sums[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

struct Q3MoeAttentionParams {
    uint heads, kvHeads, dim, pos, rotary, capacity;
    float base;
    uint tile;
};

struct Q3MoeQkBatchParams {
    uint heads, kvHeads, dim, pos, rotary, capacity;
    float base;
    uint inStride, rows, pad0, pad1, pad2;
};

struct Q3MoeAttnBatchParams {
    uint heads, kvHeads, dim, pos, rows, capacity, inStride, outStride, tile, rowBase, useF16, pad2;
};

struct Q3MoeRouterParams {
    uint hidden, experts, topK, tokens, normTopK;
    float eps;
    uint pad0, pad1;
};

struct Q3MoeFguParams {
    uint hidden, expertFfn, topK, tokens;
    uint gateRowBytes, gateExpBytes, upRowBytes, upExpBytes;
};

struct Q3MoeDownParams {
    uint hidden, expertFfn, topK, tokens;
    uint downRowBytes, downExpBytes, pad0, pad1;
};

// ---------------------------------------------------------------------------
// 1. Qwen3-MoE Q/K per-head RMSNorm + NEOX Halves RoPE + FP16 KV Cache Write
//    packed layout per row: Q [heads * dim], K [kvHeads * dim], V [kvHeads * dim]
// ---------------------------------------------------------------------------
kernel void q3moe_qk(device float *packed [[buffer(0)]],
                     device const float *qw [[buffer(1)]],
                     device const float *kw [[buffer(2)]],
                     device half *kv [[buffer(3)]],
                     constant Q3MoeAttentionParams &p [[buffer(4)]],
                     uint h [[threadgroup_position_in_grid]],
                     uint j [[thread_index_in_threadgroup]]) {
    uint d = p.dim;
    if (j >= d) return;
    bool is_key = h >= p.heads;
    uint head = is_key ? (h - p.heads) : h;
    uint ki = p.heads * d + head * d;
    uint vi = (p.heads + p.kvHeads) * d + head * d;
    device float *x = packed + (is_key ? ki : head * d);

    threadgroup float sums[4], tmp[128];
    float v = x[j];
    float inv = rsqrt(moe_group_sum128(v * v, j, sums) / float(d) + 1e-6f);
    tmp[j] = v * inv * (is_key ? kw[j] : qw[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    v = tmp[j];
    if (j < p.rotary) {
        uint half_d = p.rotary >> 1u;
        uint i = j % half_d;
        float angle = float(p.pos) * pow(p.base, -float(2u * i) / float(p.rotary));
        float cs;
        float sn = sincos(angle, cs);
        v = (j < half_d) ? (v * cs - tmp[i + half_d] * sn)
                         : (v * cs + tmp[i] * sn);
    }
    if (is_key) {
        ulong kv_stride = ulong(p.kvHeads) * d;
        ulong k_idx = ulong(p.pos) * kv_stride + head * d + j;
        kv[k_idx] = half(v);
        kv[ulong(p.capacity) * kv_stride + k_idx] = half(packed[vi + j]);
    } else {
        x[j] = v;
    }
}

kernel void q3moe_qk_batch(device float *packed [[buffer(0)]],
                           device const float *qw [[buffer(1)]],
                           device const float *kw [[buffer(2)]],
                           device half *kv [[buffer(3)]],
                           constant Q3MoeQkBatchParams &p [[buffer(4)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint j [[thread_index_in_threadgroup]]) {
    uint h = group.x, r = group.y, d = p.dim;
    if (r >= p.rows || j >= d) return;
    uint pos = p.pos + r;
    bool is_key = h >= p.heads;
    uint head = is_key ? (h - p.heads) : h;
    uint ki = p.heads * d + head * d;
    uint vi = (p.heads + p.kvHeads) * d + head * d;
    device float *row_base = packed + ulong(r) * p.inStride;
    device float *x = row_base + (is_key ? ki : head * d);

    threadgroup float sums[4], tmp[128];
    float v = x[j];
    float inv = rsqrt(moe_group_sum128(v * v, j, sums) / float(d) + 1e-6f);
    tmp[j] = v * inv * (is_key ? kw[j] : qw[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    v = tmp[j];
    if (j < p.rotary) {
        uint half_d = p.rotary >> 1u;
        uint i = j % half_d;
        float angle = float(pos) * pow(p.base, -float(2u * i) / float(p.rotary));
        float cs;
        float sn = sincos(angle, cs);
        v = (j < half_d) ? (v * cs - tmp[i + half_d] * sn)
                         : (v * cs + tmp[i] * sn);
    }
    if (is_key) {
        ulong kv_stride = ulong(p.kvHeads) * d;
        ulong k_idx = ulong(pos) * kv_stride + head * d + j;
        kv[k_idx] = half(v);
        kv[ulong(p.capacity) * kv_stride + k_idx] = half(row_base[vi + j]);
    } else {
        x[j] = v;
    }
}

// ---------------------------------------------------------------------------
// 2. Qwen3-MoE Tiled GQA Attention (head_dim = 128 -> 1 float4 per SIMD lane, no gate)
// ---------------------------------------------------------------------------
kernel void q3moe_attention_tile(device const float *packed [[buffer(0)]],
                                 device const half *kv [[buffer(1)]],
                                 device float *partial [[buffer(2)]],
                                 constant Q3MoeAttentionParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint start = group.x * p.tile;
    uint min_pos = (p.rotary > 0u && p.pos + 1u > p.rotary) ? (p.pos + 1u - p.rotary) : 0u;
    uint s = max(start, min_pos);
    uint end = min(start + p.tile, p.pos + 1u);
    if (s >= end) return;
    uint head = group.y, kid = head / (p.heads / p.kvHeads);
    uint stride = p.kvHeads * p.dim, slots = (p.capacity + p.tile - 1u) / p.tile;
    device const float4 *q = reinterpret_cast<device const float4 *>(packed + head * p.dim);
    float4 qa = q[lane], va = 0.0f;
    float high = -INFINITY, den = 0.0f;
    float inv_sqrt_d = rsqrt(float(p.dim));
    ulong v_off4 = (ulong(p.capacity) * stride) / 4u;

    for (uint t = s; t < end; ++t) {
        device const half4 *k = reinterpret_cast<device const half4 *>(kv + ulong(t) * stride + kid * p.dim);
        device const half4 *v = k + v_off4;
        float score = simd_sum(dot(qa, float4(k[lane]))) * inv_sqrt_d;
        float next = max(high, score), prev = exp(high - next), w = exp(score - next);
        va = va * prev + w * float4(v[lane]);
        den = den * prev + w;
        high = next;
    }
    device float *row = partial + ulong(head * slots + group.x) * (p.dim + 4u);
    reinterpret_cast<device float4 *>(row)[lane] = va / den;
    if (lane == 0u) row[p.dim] = high + log(den);
}

kernel void q3moe_attention_merge(device const float *partial [[buffer(0)]],
                                  device float *out [[buffer(1)]],
                                  constant Q3MoeAttentionParams &p [[buffer(2)]],
                                  uint head [[threadgroup_position_in_grid]],
                                  uint j [[thread_index_in_threadgroup]]) {
    if (j >= p.dim) return;
    uint slots = (p.capacity + p.tile - 1u) / p.tile;
    uint min_pos = (p.rotary > 0u && p.pos + 1u > p.rotary) ? (p.pos + 1u - p.rotary) : 0u;
    uint first_tile = min_pos / p.tile;
    uint n_tiles = p.pos / p.tile;
    device const float *row = partial + ulong(head * slots + first_tile) * (p.dim + 4u);
    if (first_tile == n_tiles) {
        out[head * p.dim + j] = row[j];
        return;
    }
    float high = -INFINITY, den = 0.0f, acc = 0.0f;
    for (uint t = first_tile; t <= n_tiles; ++t, row += p.dim + 4u) {
        float score = row[p.dim], next = max(high, score);
        float prev = exp(high - next), w = exp(score - next);
        acc = acc * prev + w * row[j];
        den = den * prev + w;
        high = next;
    }
    out[head * p.dim + j] = acc / den;
}

kernel void q3moe_attention_tile_batch(device const float *packed [[buffer(0)]],
                                       device const half *kv [[buffer(1)]],
                                       device float *partial [[buffer(2)]],
                                       constant Q3MoeAttnBatchParams &p [[buffer(3)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint q_local = group.z * 4u;
    uint r0 = p.rowBase + q_local;
    if (r0 >= p.rows) return;
    uint start = group.x * p.tile;
    uint max_pos = p.pos + min(r0 + 3u, p.rows - 1u);
    if (start > max_pos) return;
    uint head = group.y, kid = head / (p.heads / p.kvHeads);
    uint stride = p.kvHeads * p.dim, slots = (p.capacity + p.tile - 1u) / p.tile;
    float inv_sqrt_d = rsqrt(float(p.dim));

    float4 qa[4], va[4];
    float high[4], den[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        uint r = min(r0 + q, p.rows - 1u);
        device const float4 *qptr = reinterpret_cast<device const float4 *>(packed + ulong(r) * p.inStride + head * p.dim);
        qa[q] = qptr[lane];
        va[q] = 0.0f;
        high[q] = -INFINITY;
        den[q] = 0.0f;
    }

    uint end = min(start + p.tile, max_pos + 1u);
    ulong v_off4 = (ulong(p.capacity) * stride) / 4u;
    for (uint t = start; t < end; ++t) {
        device const half4 *k = reinterpret_cast<device const half4 *>(kv + ulong(t) * stride + kid * p.dim);
        device const half4 *v = k + v_off4;
        float4 ka = float4(k[lane]);
        float4 v0 = float4(v[lane]);
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 4u; ++q) {
            uint qpos = p.pos + r0 + q;
            uint min_q = (p.pad2 > 0u && qpos + 1u > p.pad2) ? (qpos + 1u - p.pad2) : 0u;
            if (r0 + q < p.rows && t >= min_q && t <= qpos) {
                float score = simd_sum(dot(qa[q], ka)) * inv_sqrt_d;
                float next = max(high[q], score), prev = exp(high[q] - next), w = exp(score - next);
                va[q] = va[q] * prev + w * v0;
                den[q] = den[q] * prev + w;
                high[q] = next;
            }
        }
    }

    ulong partial_row_stride = ulong(p.heads) * slots * (p.dim + 4u);
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        uint r = r0 + q;
        if (r < p.rows && p.pos + r >= start && den[q] > 0.0f) {
            device float *row = partial + ulong(q_local + q) * partial_row_stride
                              + ulong(head * slots + group.x) * (p.dim + 4u);
            reinterpret_cast<device float4 *>(row)[lane] = va[q] / den[q];
            if (lane == 0u) row[p.dim] = high[q] + log(den[q]);
        }
    }
}

kernel void q3moe_attention_merge_batch(device const float *partial [[buffer(0)]],
                                        device void *out_raw [[buffer(1)]],
                                        constant Q3MoeAttnBatchParams &p [[buffer(2)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint j [[thread_index_in_threadgroup]]) {
    uint head = group.x, local_r = group.y;
    uint r = p.rowBase + local_r;
    if (j >= p.dim) return;
    if (r >= p.rows) {
        if (p.useF16 != 0u) {
            reinterpret_cast<device half *>(out_raw)[ulong(r) * p.outStride + head * p.dim + j] = half(0.0f);
        } else {
            reinterpret_cast<device float *>(out_raw)[ulong(r) * p.outStride + head * p.dim + j] = 0.0f;
        }
        return;
    }
    uint pos = p.pos + r;
    uint slots = (p.capacity + p.tile - 1u) / p.tile;
    uint min_pos = (p.pad2 > 0u && pos + 1u > p.pad2) ? (pos + 1u - p.pad2) : 0u;
    uint first_tile = min_pos / p.tile;
    uint n_tiles = pos / p.tile;
    ulong partial_row_stride = ulong(p.heads) * slots * (p.dim + 4u);
    device const float *row = partial + ulong(local_r) * partial_row_stride + ulong(head * slots + first_tile) * (p.dim + 4u);

    float high = -INFINITY, den = 0.0f, acc = 0.0f;
    for (uint t = first_tile; t <= n_tiles; ++t, row += p.dim + 4u) {
        float score = row[p.dim], next = max(high, score);
        float prev = exp(high - next), w = exp(score - next);
        acc = acc * prev + w * row[j];
        den = den * prev + w;
        high = next;
    }
    float val = acc / den;
    if (p.useF16 != 0u) {
        reinterpret_cast<device half *>(out_raw)[ulong(r) * p.outStride + head * p.dim + j] = half(val);
    } else {
        reinterpret_cast<device float *>(out_raw)[ulong(r) * p.outStride + head * p.dim + j] = val;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused FFN RMSNorm + F32 Router GEMV + Softmax + Renormalized Top-K
// ---------------------------------------------------------------------------
kernel void q3moe_router_topk(device const float4 *x4 [[buffer(0)]],
                              device const float4 *w_norm4 [[buffer(1)]],
                              device const float4 *w_router4 [[buffer(2)]],
                              device float4 *h_out4 [[buffer(3)]],
                              device uint *top_ids [[buffer(4)]],
                              device float *top_weights [[buffer(5)]],
                              constant Q3MoeRouterParams &p [[buffer(6)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.tokens) return;
    uint hidden4 = p.hidden >> 2u;
    ulong x_base4 = ulong(t) * hidden4;

    threadgroup float sums[4];
    threadgroup float4 sh_h[1024]; // supports hidden up to 4096
    threadgroup float sh_prob[256]; // supports experts up to 256

    float sq = 0.0f;
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 v = x4[x_base4 + i];
        sq += dot(v, v);
    }
    float inv_rms = rsqrt(moe_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 hv = x4[x_base4 + i] * (inv_rms * w_norm4[i]);
        sh_h[i] = hv;
        h_out4[x_base4 + i] = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    float local_max = -INFINITY;
    for (uint e = simd; e < p.experts; e += 4u) {
        device const float4 *rw = w_router4 + ulong(e) * hidden4;
        float acc = 0.0f;
        for (uint i = lane; i < hidden4; i += 32u) {
            acc += dot(rw[i], sh_h[i]);
        }
        float logit = simd_sum(acc);
        if (lane == 0u) {
            sh_prob[e] = logit;
            local_max = max(local_max, logit);
        }
    }
    if (lane == 0u) sums[simd] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_logit = max(max(sums[0], sums[1]), max(sums[2], sums[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sum_part = 0.0f;
    for (uint e = tid; e < p.experts; e += 128u) {
        float ev = exp(sh_prob[e] - max_logit);
        sh_prob[e] = ev;
        exp_sum_part += ev;
    }
    float exp_total = moe_group_sum128(exp_sum_part, tid, sums);
    for (uint e = tid; e < p.experts; e += 128u) {
        sh_prob[e] /= exp_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        uint chosen_e[16];
        float chosen_w[16];
        float wsum = 0.0f;
        uint k_lim = min(p.topK, 16u);
        for (uint s = 0u; s < k_lim; ++s) {
            float my_p = -1.0f;
            uint my_e = 0xffffffffu;
            for (uint e = lane; e < p.experts; e += 32u) {
                float pv = sh_prob[e];
                if (pv > my_p) {
                    my_p = pv;
                    my_e = e;
                }
            }
            float best_p = simd_max(my_p);
            uint best_e = simd_min((my_p == best_p) ? my_e : 0xffffffffu);
            if (lane == 0u) {
                chosen_e[s] = best_e;
                chosen_w[s] = best_p;
                wsum += best_p;
                sh_prob[best_e] = -2.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float inv_w = (p.normTopK != 0u && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            ulong out_base = ulong(t) * p.topK;
            for (uint s = 0u; s < k_lim; ++s) {
                top_ids[out_base + s] = chosen_e[s];
                top_weights[out_base + s] = chosen_w[s] * inv_w;
            }
        }
    }
}

// 3b. Multi-WG Parallel FFN RMSNorm + Router GEMV (32 WGs across all GPU cores)
kernel void q3moe_norm_router(device const float4 *x4 [[buffer(0)]],
                              device const float4 *w_norm4 [[buffer(1)]],
                              device const float4 *w_router4 [[buffer(2)]],
                              device float4 *h_out4 [[buffer(3)]],
                              device float *router_logits [[buffer(4)]],
                              constant Q3MoeRouterParams &p [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    uint g = tg.x, t = tg.y;
    if (t >= p.tokens) return;
    uint hidden4 = p.hidden >> 2u;
    ulong x_base4 = ulong(t) * hidden4;

    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 v = x4[x_base4 + i];
        sq += dot(v, v);
    }
    float inv_rms = rsqrt(moe_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    if (g == 0u) {
        for (uint i = tid; i < hidden4; i += 128u) {
            h_out4[x_base4 + i] = x4[x_base4 + i] * (inv_rms * w_norm4[i]);
        }
    }

    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    uint e0 = g * 8u + simd * 2u;
    if (e0 + 1u < p.experts) {
        device const float4 *rw0 = w_router4 + ulong(e0) * hidden4;
        device const float4 *rw1 = rw0 + hidden4;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint i = lane; i < hidden4; i += 32u) {
            float4 hv = x4[x_base4 + i] * (inv_rms * w_norm4[i]);
            acc0 += dot(rw0[i], hv);
            acc1 += dot(rw1[i], hv);
        }
        float l0 = simd_sum(acc0), l1 = simd_sum(acc1);
        if (lane == 0u) {
            ulong dst = ulong(t) * p.experts + e0;
            router_logits[dst] = l0;
            router_logits[dst + 1u] = l1;
        }
    } else if (e0 < p.experts) {
        device const float4 *rw0 = w_router4 + ulong(e0) * hidden4;
        float acc0 = 0.0f;
        for (uint i = lane; i < hidden4; i += 32u) {
            float4 hv = x4[x_base4 + i] * (inv_rms * w_norm4[i]);
            acc0 += dot(rw0[i], hv);
        }
        float l0 = simd_sum(acc0);
        if (lane == 0u) {
            router_logits[ulong(t) * p.experts + e0] = l0;
        }
    }
}

kernel void q3moe_topk_softmax(device const float *router_logits [[buffer(0)]],
                               device uint *top_ids [[buffer(1)]],
                               device float *top_weights [[buffer(2)]],
                               constant Q3MoeRouterParams &p [[buffer(3)]],
                               uint t [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.tokens) return;
    threadgroup float sums[4];
    threadgroup float sh_prob[256];
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    ulong base = ulong(t) * p.experts;

    float local_max = -INFINITY;
    for (uint e = tid; e < p.experts; e += 128u) {
        float v = router_logits[base + e];
        sh_prob[e] = v;
        local_max = max(local_max, v);
    }
    float sm_part = simd_max(local_max);
    if (lane == 0u) sums[simd] = sm_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_logit = max(max(sums[0], sums[1]), max(sums[2], sums[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float exp_sum_part = 0.0f;
    for (uint e = tid; e < p.experts; e += 128u) {
        float ev = exp(sh_prob[e] - max_logit);
        sh_prob[e] = ev;
        exp_sum_part += ev;
    }
    float exp_total = moe_group_sum128(exp_sum_part, tid, sums);
    for (uint e = tid; e < p.experts; e += 128u) {
        sh_prob[e] /= exp_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        uint chosen_e[16];
        float chosen_w[16];
        float wsum = 0.0f;
        uint k_lim = min(p.topK, 16u);
        for (uint s = 0u; s < k_lim; ++s) {
            float my_p = -1.0f;
            uint my_e = 0xffffffffu;
            for (uint e = lane; e < p.experts; e += 32u) {
                float pv = sh_prob[e];
                if (pv > my_p) {
                    my_p = pv;
                    my_e = e;
                }
            }
            float best_p = simd_max(my_p);
            uint best_e = simd_min((my_p == best_p) ? my_e : 0xffffffffu);
            if (lane == 0u) {
                chosen_e[s] = best_e;
                chosen_w[s] = best_p;
                wsum += best_p;
                sh_prob[best_e] = -2.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float inv_w = (p.normTopK != 0u && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            ulong out_base = ulong(t) * p.topK;
            for (uint s = 0u; s < k_lim; ++s) {
                top_ids[out_base + s] = chosen_e[s];
                top_weights[out_base + s] = chosen_w[s] * inv_w;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Routed 8-Expert Gate + Up + SwiGLU (interleaved 4-stream DRAM MLP)
// ---------------------------------------------------------------------------
static inline void eval_kquant_fgu_2rows(device const uchar *g0,
                                         device const uchar *g1,
                                         device const uchar *u0,
                                         device const uchar *u1,
                                         device const float4 *x4,
                                         uint k_blocks,
                                         uint lane,
                                         bool five_bit,
                                         thread float &sg0,
                                         thread float &sg1,
                                         thread float &su0,
                                         thread float &su1) {
    uint blk_b = five_bit ? 176u : 144u;
    uint q_off = five_bit ? 48u : 16u;
    uint lane8 = lane & 7u;
    for (uint k = lane >> 3u; k < k_blocks; k += 4u) {
        device const uchar *gb0 = g0 + k * blk_b, *gb1 = g1 + k * blk_b;
        device const uchar *ub0 = u0 + k * blk_b, *ub1 = u1 + k * blk_b;
        device const half *gd0 = reinterpret_cast<device const half *>(gb0);
        device const half *gd1 = reinterpret_cast<device const half *>(gb1);
        device const half *ud0 = reinterpret_cast<device const half *>(ub0);
        device const half *ud1 = reinterpret_cast<device const half *>(ub1);
        float gdA0 = float(gd0[0]), gdA1 = float(gd0[1]);
        float gdB0 = float(gd1[0]), gdB1 = float(gd1[1]);
        float udA0 = float(ud0[0]), udA1 = float(ud0[1]);
        float udB0 = float(ud1[0]), udB1 = float(ud1[1]);
        device const uchar *gsA = gb0 + 4, *gsB = gb1 + 4;
        device const uchar *usA = ub0 + 4, *usB = ub1 + 4;
        uchar4 ghiA = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(gb0 + 16u + 4u * lane8) : uchar4(0);
        uchar4 ghiB = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(gb1 + 16u + 4u * lane8) : uchar4(0);
        uchar4 uhiA = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(ub0 + 16u + 4u * lane8) : uchar4(0);
        uchar4 uhiB = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(ub1 + 16u + 4u * lane8) : uchar4(0);
        #pragma clang loop unroll(full)
        for (uint pr = 0u; pr < 4u; ++pr) {
            uint j0 = 2u * pr, j1 = j0 + 1u;
            float4 v0 = x4[64u * k + 8u * j0 + lane8];
            float4 v1 = x4[64u * k + 8u * j1 + lane8];
            float xs0 = v0.x + v0.y + v0.z + v0.w;
            float xs1 = v1.x + v1.y + v1.z + v1.w;
            uint qpos = q_off + 32u * pr + 4u * lane8;

            uint sc0 = j0 < 4u ? (gsA[j0] & 63u) : ((gsA[j0 + 4u] & 15u) | ((gsA[j0 - 4u] >> 6u) << 4u));
            uint mn0 = j0 < 4u ? (gsA[j0 + 4u] & 63u) : ((gsA[j0 + 4u] >> 4u) | ((gsA[j0] >> 6u) << 4u));
            uint sc1 = j1 < 4u ? (gsA[j1] & 63u) : ((gsA[j1 + 4u] & 15u) | ((gsA[j1 - 4u] >> 6u) << 4u));
            uint mn1 = j1 < 4u ? (gsA[j1 + 4u] & 63u) : ((gsA[j1 + 4u] >> 4u) | ((gsA[j1] >> 6u) << 4u));
            uchar4 pk = *reinterpret_cast<device const packed_uchar4 *>(gb0 + qpos);
            uchar4 q0 = pk & 15u, q1 = pk >> 4u;
            if (five_bit) { q0 |= ((ghiA >> j0) & 1u) << 4u; q1 |= ((ghiA >> j1) & 1u) << 4u; }
            sg0 += (gdA0 * float(sc0)) * dot(float4(q0), v0) - (gdA1 * float(mn0)) * xs0;
            sg0 += (gdA0 * float(sc1)) * dot(float4(q1), v1) - (gdA1 * float(mn1)) * xs1;

            sc0 = j0 < 4u ? (gsB[j0] & 63u) : ((gsB[j0 + 4u] & 15u) | ((gsB[j0 - 4u] >> 6u) << 4u));
            mn0 = j0 < 4u ? (gsB[j0 + 4u] & 63u) : ((gsB[j0 + 4u] >> 4u) | ((gsB[j0] >> 6u) << 4u));
            sc1 = j1 < 4u ? (gsB[j1] & 63u) : ((gsB[j1 + 4u] & 15u) | ((gsB[j1 - 4u] >> 6u) << 4u));
            mn1 = j1 < 4u ? (gsB[j1 + 4u] & 63u) : ((gsB[j1 + 4u] >> 4u) | ((gsB[j1] >> 6u) << 4u));
            pk = *reinterpret_cast<device const packed_uchar4 *>(gb1 + qpos);
            q0 = pk & 15u; q1 = pk >> 4u;
            if (five_bit) { q0 |= ((ghiB >> j0) & 1u) << 4u; q1 |= ((ghiB >> j1) & 1u) << 4u; }
            sg1 += (gdB0 * float(sc0)) * dot(float4(q0), v0) - (gdB1 * float(mn0)) * xs0;
            sg1 += (gdB0 * float(sc1)) * dot(float4(q1), v1) - (gdB1 * float(mn1)) * xs1;

            sc0 = j0 < 4u ? (usA[j0] & 63u) : ((usA[j0 + 4u] & 15u) | ((usA[j0 - 4u] >> 6u) << 4u));
            mn0 = j0 < 4u ? (usA[j0 + 4u] & 63u) : ((usA[j0 + 4u] >> 4u) | ((usA[j0] >> 6u) << 4u));
            sc1 = j1 < 4u ? (usA[j1] & 63u) : ((usA[j1 + 4u] & 15u) | ((usA[j1 - 4u] >> 6u) << 4u));
            mn1 = j1 < 4u ? (usA[j1 + 4u] & 63u) : ((usA[j1 + 4u] >> 4u) | ((usA[j1] >> 6u) << 4u));
            pk = *reinterpret_cast<device const packed_uchar4 *>(ub0 + qpos);
            q0 = pk & 15u; q1 = pk >> 4u;
            if (five_bit) { q0 |= ((uhiA >> j0) & 1u) << 4u; q1 |= ((uhiA >> j1) & 1u) << 4u; }
            su0 += (udA0 * float(sc0)) * dot(float4(q0), v0) - (udA1 * float(mn0)) * xs0;
            su0 += (udA0 * float(sc1)) * dot(float4(q1), v1) - (udA1 * float(mn1)) * xs1;

            sc0 = j0 < 4u ? (usB[j0] & 63u) : ((usB[j0 + 4u] & 15u) | ((usB[j0 - 4u] >> 6u) << 4u));
            mn0 = j0 < 4u ? (usB[j0 + 4u] & 63u) : ((usB[j0 + 4u] >> 4u) | ((usB[j0] >> 6u) << 4u));
            sc1 = j1 < 4u ? (usB[j1] & 63u) : ((usB[j1 + 4u] & 15u) | ((usB[j1 - 4u] >> 6u) << 4u));
            mn1 = j1 < 4u ? (usB[j1 + 4u] & 63u) : ((usB[j1 + 4u] >> 4u) | ((usB[j1] >> 6u) << 4u));
            pk = *reinterpret_cast<device const packed_uchar4 *>(ub1 + qpos);
            q0 = pk & 15u; q1 = pk >> 4u;
            if (five_bit) { q0 |= ((uhiB >> j0) & 1u) << 4u; q1 |= ((uhiB >> j1) & 1u) << 4u; }
            su1 += (udB0 * float(sc0)) * dot(float4(q0), v0) - (udB1 * float(mn0)) * xs0;
            su1 += (udB0 * float(sc1)) * dot(float4(q1), v1) - (udB1 * float(mn1)) * xs1;
        }
    }
}

static inline void eval_q6k_fgu_2rows(device const uchar *g0,
                                      device const uchar *g1,
                                      device const uchar *u0,
                                      device const uchar *u1,
                                      device const float4 *x4,
                                      uint k_blocks,
                                      uint lane,
                                      thread float &sg0,
                                      thread float &sg1,
                                      thread float &su0,
                                      thread float &su1) {
    uint lane8 = lane & 7u;
    for (uint k = lane >> 3u; k < k_blocks; k += 4u) {
        device const uchar *gb0 = g0 + k * 210u, *gb1 = g1 + k * 210u;
        device const uchar *ub0 = u0 + k * 210u, *ub1 = u1 + k * 210u;
        float gsc0 = float(*reinterpret_cast<device const half *>(gb0 + 208));
        float gsc1 = float(*reinterpret_cast<device const half *>(gb1 + 208));
        float usc0 = float(*reinterpret_cast<device const half *>(ub0 + 208));
        float usc1 = float(*reinterpret_cast<device const half *>(ub1 + 208));
        device const char *gs0 = reinterpret_cast<device const char *>(gb0 + 192);
        device const char *gs1 = reinterpret_cast<device const char *>(gb1 + 192);
        device const char *us0 = reinterpret_cast<device const char *>(ub0 + 192);
        device const char *us1 = reinterpret_cast<device const char *>(ub1 + 192);
        float sum_g0 = 0.0f, sum_g1 = 0.0f, sum_u0 = 0.0f, sum_u1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint h = 0u; h < 2u; ++h) {
            uchar4 ghi0 = *reinterpret_cast<device const packed_uchar4 *>(gb0 + 128u + 32u * h + 4u * lane8);
            uchar4 ghi1 = *reinterpret_cast<device const packed_uchar4 *>(gb1 + 128u + 32u * h + 4u * lane8);
            uchar4 uhi0 = *reinterpret_cast<device const packed_uchar4 *>(ub0 + 128u + 32u * h + 4u * lane8);
            uchar4 uhi1 = *reinterpret_cast<device const packed_uchar4 *>(ub1 + 128u + 32u * h + 4u * lane8);
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 2u; ++c) {
                float4 vx0 = x4[64u * k + 32u * h + 8u * c + lane8];
                float4 vx1 = x4[64u * k + 32u * h + 8u * c + 16u + lane8];
                uint g = 8u * h + 2u * c + (lane8 >> 2u);
                uint lo_off = 64u * h + 32u * c + 4u * lane8;

                uchar4 lo = *reinterpret_cast<device const packed_uchar4 *>(gb0 + lo_off);
                float4 a = float4((lo & 15u) | (((ghi0 >> (2u * c)) & 3u) << 4u)) - 32.0f;
                float4 z = float4((lo >> 4u) | (((ghi0 >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
                sum_g0 += float(gs0[g]) * dot(a, vx0) + float(gs0[g + 4u]) * dot(z, vx1);

                lo = *reinterpret_cast<device const packed_uchar4 *>(gb1 + lo_off);
                a = float4((lo & 15u) | (((ghi1 >> (2u * c)) & 3u) << 4u)) - 32.0f;
                z = float4((lo >> 4u) | (((ghi1 >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
                sum_g1 += float(gs1[g]) * dot(a, vx0) + float(gs1[g + 4u]) * dot(z, vx1);

                lo = *reinterpret_cast<device const packed_uchar4 *>(ub0 + lo_off);
                a = float4((lo & 15u) | (((uhi0 >> (2u * c)) & 3u) << 4u)) - 32.0f;
                z = float4((lo >> 4u) | (((uhi0 >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
                sum_u0 += float(us0[g]) * dot(a, vx0) + float(us0[g + 4u]) * dot(z, vx1);

                lo = *reinterpret_cast<device const packed_uchar4 *>(ub1 + lo_off);
                a = float4((lo & 15u) | (((uhi1 >> (2u * c)) & 3u) << 4u)) - 32.0f;
                z = float4((lo >> 4u) | (((uhi1 >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
                sum_u1 += float(us1[g]) * dot(a, vx0) + float(us1[g + 4u]) * dot(z, vx1);
            }
        }
        sg0 += gsc0 * sum_g0;
        sg1 += gsc1 * sum_g1;
        su0 += usc0 * sum_u0;
        su1 += usc1 * sum_u1;
    }
}

#define DEFINE_Q3MOE_FGU(SUFFIX, CALL_GATE_UP) \
kernel void q3moe_fgu_##SUFFIX(device const uchar *Wg [[buffer(0)]], \
                               device const uchar *Wu [[buffer(1)]], \
                               device const float4 *h4 [[buffer(2)]], \
                               device const uint *top_ids [[buffer(3)]], \
                               device float *mid [[buffer(4)]], \
                               constant Q3MoeFguParams &p [[buffer(5)]], \
                               uint3 tg [[threadgroup_position_in_grid]], \
                               uint simd [[simdgroup_index_in_threadgroup]], \
                               uint lane [[thread_index_in_simdgroup]]) { \
    uint t = tg.z; \
    uint row0 = tg.x * 8u + simd * 2u; \
    if (t >= p.tokens || row0 >= p.expertFfn) return; \
    bool has2 = (row0 + 1u < p.expertFfn); \
    uint row1 = has2 ? (row0 + 1u) : row0; \
    uint slot = tg.y; \
    uint e = top_ids[t * p.topK + slot]; \
    device const uchar *g0 = Wg + ulong(e) * p.gateExpBytes + ulong(row0) * p.gateRowBytes; \
    device const uchar *g1 = Wg + ulong(e) * p.gateExpBytes + ulong(row1) * p.gateRowBytes; \
    device const uchar *u0 = Wu + ulong(e) * p.upExpBytes + ulong(row0) * p.upRowBytes; \
    device const uchar *u1 = Wu + ulong(e) * p.upExpBytes + ulong(row1) * p.upRowBytes; \
    device const float4 *x_t = h4 + ulong(t) * (p.hidden >> 2u); \
    uint k_blocks = p.hidden >> 8u; \
    float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f; \
    CALL_GATE_UP; \
    float gv0 = simd_sum(sg0), gv1 = simd_sum(sg1); \
    float uv0 = simd_sum(su0), uv1 = simd_sum(su1); \
    if (lane == 0u) { \
        ulong dst = ulong(t * p.topK + slot) * p.expertFfn + row0; \
        mid[dst] = (gv0 / (1.0f + exp(-gv0))) * uv0; \
        if (has2) mid[dst + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1; \
    } \
}

DEFINE_Q3MOE_FGU(q4k, eval_kquant_fgu_2rows(g0, g1, u0, u1, x_t, k_blocks, lane, false, sg0, sg1, su0, su1))
DEFINE_Q3MOE_FGU(q5k, eval_kquant_fgu_2rows(g0, g1, u0, u1, x_t, k_blocks, lane, true, sg0, sg1, su0, su1))
DEFINE_Q3MOE_FGU(q6k, eval_q6k_fgu_2rows(g0, g1, u0, u1, x_t, k_blocks, lane, sg0, sg1, su0, su1))

// ---------------------------------------------------------------------------
// 5. Fused Weighted Top-K Down + In-Place Residual Add (All 32 lanes active/superblock)
// ---------------------------------------------------------------------------
static inline void unpack_kquant_pair_scales(device const uchar *b,
                                             uint pr,
                                             thread uint &sc0,
                                             thread uint &mn0,
                                             thread uint &sc1,
                                             thread uint &mn1) {
    uint3 sw = uint3(*reinterpret_cast<device const packed_uint3 *>(b + 4));
    uint sh = (pr & 1u) * 16u;
    uint wx = sw.x >> sh, wy = sw.y >> sh, wz = sw.z >> sh;
    uint lo_sc = wx & 0x3f3fu;
    uint lo_mn = wy & 0x3f3fu;
    uint hi_sc = (wz & 0x0f0fu) | ((wx >> 2u) & 0x3030u);
    uint hi_mn = ((wz >> 4u) & 0x0f0fu) | ((wy >> 2u) & 0x3030u);
    uint sc_pair = select(lo_sc, hi_sc, pr >= 2u);
    uint mn_pair = select(lo_mn, hi_mn, pr >= 2u);
    sc0 = sc_pair & 0xffu;
    sc1 = (sc_pair >> 8u) & 0xffu;
    mn0 = mn_pair & 0xffu;
    mn1 = (mn_pair >> 8u) & 0xffu;
}

static inline float2 eval_kquant_all32_2rows(device const uchar *r0,
                                             device const uchar *r1,
                                             device const float4 *x4,
                                             uint k_blocks,
                                             uint lane,
                                             bool five_bit) {
    uint blk_b = five_bit ? 176u : 144u;
    uint q_off = five_bit ? 48u : 16u;
    uint pr = lane >> 3u;
    uint lane8 = lane & 7u;
    uint j0 = 2u * pr, j1 = j0 + 1u;
    uint qpos = q_off + 32u * pr + 4u * lane8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = 0u; k < k_blocks; ++k) {
        device const uchar *b0 = r0 + k * blk_b;
        device const uchar *b1 = r1 + k * blk_b;
        device const half *d0 = reinterpret_cast<device const half *>(b0);
        device const half *d1 = reinterpret_cast<device const half *>(b1);
        float dA0 = float(d0[0]), dA1 = float(d0[1]);
        float dB0 = float(d1[0]), dB1 = float(d1[1]);
        uchar4 hiA = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(b0 + 16u + 4u * lane8) : uchar4(0);
        uchar4 hiB = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(b1 + 16u + 4u * lane8) : uchar4(0);
        float4 v0 = x4[64u * k + 8u * j0 + lane8];
        float4 v1 = x4[64u * k + 8u * j1 + lane8];
        float xs0 = v0.x + v0.y + v0.z + v0.w;
        float xs1 = v1.x + v1.y + v1.z + v1.w;

        uint scA0, mnA0, scA1, mnA1;
        unpack_kquant_pair_scales(b0, pr, scA0, mnA0, scA1, mnA1);
        uchar4 pkA = *reinterpret_cast<device const packed_uchar4 *>(b0 + qpos);
        uchar4 qA0 = pkA & 15u, qA1 = pkA >> 4u;
        if (five_bit) { qA0 |= ((hiA >> j0) & 1u) << 4u; qA1 |= ((hiA >> j1) & 1u) << 4u; }
        acc0 += (dA0 * float(scA0)) * dot(float4(qA0), v0) - (dA1 * float(mnA0)) * xs0;
        acc0 += (dA0 * float(scA1)) * dot(float4(qA1), v1) - (dA1 * float(mnA1)) * xs1;

        uint scB0, mnB0, scB1, mnB1;
        unpack_kquant_pair_scales(b1, pr, scB0, mnB0, scB1, mnB1);
        uchar4 pkB = *reinterpret_cast<device const packed_uchar4 *>(b1 + qpos);
        uchar4 qB0 = pkB & 15u, qB1 = pkB >> 4u;
        if (five_bit) { qB0 |= ((hiB >> j0) & 1u) << 4u; qB1 |= ((hiB >> j1) & 1u) << 4u; }
        acc1 += (dB0 * float(scB0)) * dot(float4(qB0), v0) - (dB1 * float(mnB0)) * xs0;
        acc1 += (dB0 * float(scB1)) * dot(float4(qB1), v1) - (dB1 * float(mnB1)) * xs1;
    }
    return float2(acc0, acc1);
}

static inline float2 eval_q6k_all32_2rows(device const uchar *r0,
                                          device const uchar *r1,
                                          device const float4 *x4,
                                          uint k_blocks,
                                          uint lane) {
    uint h = lane >> 4u;
    uint c = (lane >> 3u) & 1u;
    uint lane8 = lane & 7u;
    uint g = 8u * h + 2u * c + (lane8 >> 2u);
    uint hi_off = 128u + 32u * h + 4u * lane8;
    uint lo_off = 64u * h + 32u * c + 4u * lane8;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = 0u; k < k_blocks; ++k) {
        device const uchar *b0 = r0 + k * 210u;
        device const uchar *b1 = r1 + k * 210u;
        float sc0 = float(*reinterpret_cast<device const half *>(b0 + 208));
        float sc1 = float(*reinterpret_cast<device const half *>(b1 + 208));
        device const char *s0 = reinterpret_cast<device const char *>(b0 + 192);
        device const char *s1 = reinterpret_cast<device const char *>(b1 + 192);
        float4 vx0 = x4[64u * k + 32u * h + 8u * c + lane8];
        float4 vx1 = x4[64u * k + 32u * h + 8u * c + 16u + lane8];

        uchar4 hi0 = *reinterpret_cast<device const packed_uchar4 *>(b0 + hi_off);
        uchar4 lo0 = *reinterpret_cast<device const packed_uchar4 *>(b0 + lo_off);
        float4 a0 = float4((lo0 & 15u) | (((hi0 >> (2u * c)) & 3u) << 4u)) - 32.0f;
        float4 z0 = float4((lo0 >> 4u) | (((hi0 >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
        acc0 += sc0 * (float(s0[g]) * dot(a0, vx0) + float(s0[g + 4u]) * dot(z0, vx1));

        uchar4 hi1 = *reinterpret_cast<device const packed_uchar4 *>(b1 + hi_off);
        uchar4 lo1 = *reinterpret_cast<device const packed_uchar4 *>(b1 + lo_off);
        float4 a1 = float4((lo1 & 15u) | (((hi1 >> (2u * c)) & 3u) << 4u)) - 32.0f;
        float4 z1 = float4((lo1 >> 4u) | (((hi1 >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
        acc1 += sc1 * (float(s1[g]) * dot(a1, vx0) + float(s1[g + 4u]) * dot(z1, vx1));
    }
    return float2(acc0, acc1);
}

#define DEFINE_Q3MOE_DOWN(SUFFIX, EVAL_FN) \
kernel void q3moe_down_res_##SUFFIX(device const uchar *Wd [[buffer(0)]], \
                                    device const float4 *mid4 [[buffer(1)]], \
                                    device const uint *top_ids [[buffer(2)]], \
                                    device const float *top_weights [[buffer(3)]], \
                                    device float *x_res [[buffer(4)]], \
                                    constant Q3MoeDownParams &p [[buffer(5)]], \
                                    uint3 tg [[threadgroup_position_in_grid]], \
                                    uint simd [[simdgroup_index_in_threadgroup]], \
                                    uint lane [[thread_index_in_simdgroup]]) { \
    uint t = tg.y; \
    uint row0 = tg.x * 8u + simd * 2u; \
    if (t >= p.tokens || row0 >= p.hidden) return; \
    bool has2 = (row0 + 1u < p.hidden); \
    uint row1 = has2 ? (row0 + 1u) : row0; \
    uint k_blocks = p.expertFfn >> 8u; \
    uint mid_stride4 = p.expertFfn >> 2u; \
    float2 tot = float2(0.0f); \
    uint slot = 0u; \
    for (; slot + 1u < p.topK; slot += 2u) { \
        uint m0 = t * p.topK + slot, m1 = m0 + 1u; \
        uint e0 = top_ids[m0], e1 = top_ids[m1]; \
        float w0 = top_weights[m0], w1 = top_weights[m1]; \
        device const uchar *d0a = Wd + ulong(e0) * p.downExpBytes + ulong(row0) * p.downRowBytes; \
        device const uchar *d1a = Wd + ulong(e0) * p.downExpBytes + ulong(row1) * p.downRowBytes; \
        device const uchar *d0b = Wd + ulong(e1) * p.downExpBytes + ulong(row0) * p.downRowBytes; \
        device const uchar *d1b = Wd + ulong(e1) * p.downExpBytes + ulong(row1) * p.downRowBytes; \
        float2 sA = EVAL_FN(d0a, d1a, mid4 + ulong(m0) * mid_stride4, k_blocks, lane); \
        float2 sB = EVAL_FN(d0b, d1b, mid4 + ulong(m1) * mid_stride4, k_blocks, lane); \
        tot += w0 * sA + w1 * sB; \
    } \
    for (; slot < p.topK; ++slot) { \
        uint m0 = t * p.topK + slot; \
        uint e0 = top_ids[m0]; \
        float w0 = top_weights[m0]; \
        device const uchar *d0a = Wd + ulong(e0) * p.downExpBytes + ulong(row0) * p.downRowBytes; \
        device const uchar *d1a = Wd + ulong(e0) * p.downExpBytes + ulong(row1) * p.downRowBytes; \
        tot += w0 * EVAL_FN(d0a, d1a, mid4 + ulong(m0) * mid_stride4, k_blocks, lane); \
    } \
    float2 v = simd_sum(tot); \
    if (lane == 0u) { \
        ulong dst = ulong(t) * p.hidden + row0; \
        if (p.pad0 != 0u) { \
            x_res[dst] = v.x; \
            if (has2) x_res[dst + 1u] = v.y; \
        } else { \
            x_res[dst] += v.x; \
            if (has2) x_res[dst + 1u] += v.y; \
        } \
    } \
}

static inline float2 eval_q4k_down_wrap(device const uchar *r0, device const uchar *r1, device const float4 *x4, uint kb, uint lane) {
    return eval_kquant_all32_2rows(r0, r1, x4, kb, lane, false);
}
static inline float2 eval_q5k_down_wrap(device const uchar *r0, device const uchar *r1, device const float4 *x4, uint kb, uint lane) {
    return eval_kquant_all32_2rows(r0, r1, x4, kb, lane, true);
}

DEFINE_Q3MOE_DOWN(q4k, eval_q4k_down_wrap)
DEFINE_Q3MOE_DOWN(q5k, eval_q5k_down_wrap)
DEFINE_Q3MOE_DOWN(q6k, eval_q6k_all32_2rows)

// ---------------------------------------------------------------------------
// 6. Bienenelfe-1 / Kolibri-1 Extensions:
//    - Sigmoid + bias top-k router (up to 512 experts, no renorm)
//    - Q8_0 / Q5_0 block-32 routed & shared expert down projections
//    - Shared expert Q4_K gate/up/SwiGLU
//    - Fused post-RMSNorm + residual add
// ---------------------------------------------------------------------------
kernel void q3moe_topk_sigmoid_bias(device const float *router_logits [[buffer(0)]],
                                    device const float *exp_bias [[buffer(1)]],
                                    device uint *top_ids [[buffer(2)]],
                                    device float *top_weights [[buffer(3)]],
                                    constant Q3MoeRouterParams &p [[buffer(4)]],
                                    uint t [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.tokens) return;
    threadgroup float sh_score[512];
    threadgroup float sh_logit[512];
    uint simd = tid >> 5u;
    uint lane = tid & 31u;
    ulong base = ulong(t) * p.experts;

    for (uint e = tid; e < p.experts; e += 128u) {
        float lv = router_logits[base + e];
        sh_logit[e] = lv;
        sh_score[e] = lv + exp_bias[e];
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
                float sv = sh_score[e];
                if (sv > my_s) {
                    my_s = sv;
                    my_e = e;
                }
            }
            float best_s = simd_max(my_s);
            uint best_e = simd_min((my_s == best_s) ? my_e : 0xffffffffu);
            if (lane == 0u) {
                float w = 1.0f / (1.0f + exp(-sh_logit[best_e]));
                chosen_e[s] = best_e;
                chosen_w[s] = w;
                wsum += w;
                sh_score[best_e] = -INFINITY;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float inv_w = (p.normTopK != 0u && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            ulong out_base = ulong(t) * p.topK;
            for (uint s = 0u; s < k_lim; ++s) {
                top_ids[out_base + s] = chosen_e[s];
                top_weights[out_base + s] = chosen_w[s] * inv_w;
            }
        }
    }
}

static inline float2 eval_q8_0_2rows(device const uchar *r0,
                                     device const uchar *r1,
                                     device const float *x,
                                     uint k_blocks32,
                                     uint lane) {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = 0u; k < k_blocks32; ++k) {
        device const uchar *b0 = r0 + k * 34u;
        device const uchar *b1 = r1 + k * 34u;
        float d0 = float(*reinterpret_cast<device const half *>(b0));
        float d1 = float(*reinterpret_cast<device const half *>(b1));
        float xv = x[32u * k + lane];
        acc0 += d0 * float(reinterpret_cast<device const char *>(b0 + 2u)[lane]) * xv;
        acc1 += d1 * float(reinterpret_cast<device const char *>(b1 + 2u)[lane]) * xv;
    }
    return float2(acc0, acc1);
}

static inline float2 eval_q5_0_2rows(device const uchar *r0,
                                     device const uchar *r1,
                                     device const float *x,
                                     uint k_blocks32,
                                     uint lane) {
    float acc0 = 0.0f, acc1 = 0.0f;
    uint lo_idx = (lane < 16u) ? lane : (lane - 16u);
    bool hi_nib = (lane >= 16u);
    for (uint k = 0u; k < k_blocks32; ++k) {
        device const uchar *b0 = r0 + k * 22u;
        device const uchar *b1 = r1 + k * 22u;
        float d0 = float(*reinterpret_cast<device const half *>(b0));
        float d1 = float(*reinterpret_cast<device const half *>(b1));
        uint qh0 = uint(b0[2]) | (uint(b0[3]) << 8u) | (uint(b0[4]) << 16u) | (uint(b0[5]) << 24u);
        uint qh1 = uint(b1[2]) | (uint(b1[3]) << 8u) | (uint(b1[4]) << 16u) | (uint(b1[5]) << 24u);
        uchar pk0 = b0[6u + lo_idx];
        uchar pk1 = b1[6u + lo_idx];
        uint q0 = (hi_nib ? (pk0 >> 4u) : (pk0 & 15u)) | (((qh0 >> lane) & 1u) << 4u);
        uint q1 = (hi_nib ? (pk1 >> 4u) : (pk1 & 15u)) | (((qh1 >> lane) & 1u) << 4u);
        float xv = x[32u * k + lane];
        acc0 += d0 * float(int(q0) - 16) * xv;
        acc1 += d1 * float(int(q1) - 16) * xv;
    }
    return float2(acc0, acc1);
}

#define DEFINE_Q3MOE_DOWN_B32(SUFFIX, EVAL_FN) \
kernel void q3moe_down_res_##SUFFIX(device const uchar *Wd [[buffer(0)]], \
                                    device const float *mid [[buffer(1)]], \
                                    device const uint *top_ids [[buffer(2)]], \
                                    device const float *top_weights [[buffer(3)]], \
                                    device float *x_res [[buffer(4)]], \
                                    constant Q3MoeDownParams &p [[buffer(5)]], \
                                    uint3 tg [[threadgroup_position_in_grid]], \
                                    uint simd [[simdgroup_index_in_threadgroup]], \
                                    uint lane [[thread_index_in_simdgroup]]) { \
    uint t = tg.y; \
    uint row0 = tg.x * 8u + simd * 2u; \
    if (t >= p.tokens || row0 >= p.hidden) return; \
    bool has2 = (row0 + 1u < p.hidden); \
    uint row1 = has2 ? (row0 + 1u) : row0; \
    uint k_blocks32 = p.expertFfn >> 5u; \
    float2 tot = float2(0.0f); \
    for (uint slot = 0u; slot < p.topK; ++slot) { \
        uint m0 = t * p.topK + slot; \
        uint e0 = top_ids[m0]; \
        float w0 = top_weights[m0]; \
        device const uchar *d0a = Wd + ulong(e0) * p.downExpBytes + ulong(row0) * p.downRowBytes; \
        device const uchar *d1a = Wd + ulong(e0) * p.downExpBytes + ulong(row1) * p.downRowBytes; \
        tot += w0 * EVAL_FN(d0a, d1a, mid + ulong(m0) * p.expertFfn, k_blocks32, lane); \
    } \
    float2 v = simd_sum(tot); \
    if (lane == 0u) { \
        ulong dst = ulong(t) * p.hidden + row0; \
        if (p.pad0 != 0u) { \
            x_res[dst] = v.x; \
            if (has2) x_res[dst + 1u] = v.y; \
        } else { \
            x_res[dst] += v.x; \
            if (has2) x_res[dst + 1u] += v.y; \
        } \
    } \
}

DEFINE_Q3MOE_DOWN_B32(q8_0, eval_q8_0_2rows)
DEFINE_Q3MOE_DOWN_B32(q5_0, eval_q5_0_2rows)

kernel void q3moe_shexp_fgu_q4k(device const uchar *Wg [[buffer(0)]],
                                device const uchar *Wu [[buffer(1)]],
                                device const float4 *h4 [[buffer(2)]],
                                device float *mid [[buffer(3)]],
                                constant Q3MoeFguParams &p [[buffer(4)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint t = tg.y;
    uint row0 = tg.x * 8u + simd * 2u;
    if (t >= p.tokens || row0 >= p.expertFfn) return;
    bool has2 = (row0 + 1u < p.expertFfn);
    uint row1 = has2 ? (row0 + 1u) : row0;
    device const uchar *g0 = Wg + ulong(row0) * p.gateRowBytes;
    device const uchar *g1 = Wg + ulong(row1) * p.gateRowBytes;
    device const uchar *u0 = Wu + ulong(row0) * p.upRowBytes;
    device const uchar *u1 = Wu + ulong(row1) * p.upRowBytes;
    device const float4 *x_t = h4 + ulong(t) * (p.hidden >> 2u);
    uint k_blocks = p.hidden >> 8u;
    float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
    eval_kquant_fgu_2rows(g0, g1, u0, u1, x_t, k_blocks, lane, false, sg0, sg1, su0, su1);
    float gv0 = simd_sum(sg0), gv1 = simd_sum(sg1);
    float uv0 = simd_sum(su0), uv1 = simd_sum(su1);
    if (lane == 0u) {
        ulong dst = ulong(t) * p.expertFfn + row0;
        mid[dst] = (gv0 / (1.0f + exp(-gv0))) * uv0;
        if (has2) mid[dst + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
    }
}

#define DEFINE_Q3MOE_SHEXP_DOWN_B32(SUFFIX, EVAL_FN) \
kernel void q3moe_shexp_down_##SUFFIX(device const uchar *Wd [[buffer(0)]], \
                                      device const float *mid [[buffer(1)]], \
                                      device float *mlp_out [[buffer(2)]], \
                                      constant Q3MoeDownParams &p [[buffer(3)]], \
                                      uint2 tg [[threadgroup_position_in_grid]], \
                                      uint simd [[simdgroup_index_in_threadgroup]], \
                                      uint lane [[thread_index_in_simdgroup]]) { \
    uint t = tg.y; \
    uint row0 = tg.x * 8u + simd * 2u; \
    if (t >= p.tokens || row0 >= p.hidden) return; \
    bool has2 = (row0 + 1u < p.hidden); \
    uint row1 = has2 ? (row0 + 1u) : row0; \
    uint k_blocks32 = p.expertFfn >> 5u; \
    device const uchar *d0 = Wd + ulong(row0) * p.downRowBytes; \
    device const uchar *d1 = Wd + ulong(row1) * p.downRowBytes; \
    float2 v = simd_sum(EVAL_FN(d0, d1, mid + ulong(t) * p.expertFfn, k_blocks32, lane)); \
    if (lane == 0u) { \
        ulong dst = ulong(t) * p.hidden + row0; \
        mlp_out[dst] += v.x; \
        if (has2) mlp_out[dst + 1u] += v.y; \
    } \
}

DEFINE_Q3MOE_SHEXP_DOWN_B32(q8_0, eval_q8_0_2rows)
DEFINE_Q3MOE_SHEXP_DOWN_B32(q5_0, eval_q5_0_2rows)

struct Q3MoePostNormParams {
    uint hidden, tokens;
    float eps;
    uint pad0;
};

kernel void q3moe_post_norm_res(device const float4 *src4 [[buffer(0)]],
                                device const float4 *w4 [[buffer(1)]],
                                device float4 *x_res4 [[buffer(2)]],
                                constant Q3MoePostNormParams &p [[buffer(3)]],
                                uint t [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    if (t >= p.tokens) return;
    uint hidden4 = p.hidden >> 2u;
    ulong base4 = ulong(t) * hidden4;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 v = src4[base4 + i];
        sq += dot(v, v);
    }
    float inv_rms = rsqrt(moe_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < hidden4; i += 128u) {
        x_res4[base4 + i] += src4[base4 + i] * (inv_rms * w4[i]);
    }
}
