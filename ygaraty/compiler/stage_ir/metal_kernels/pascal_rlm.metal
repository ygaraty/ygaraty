#include <metal_stdlib>
using namespace metal;

struct Push {
    uint u0, u1, u2, u3, u4, u5, u6, u7;
};

static inline float silu_f32(float v) {
    return v / (1.0f + exp(-v));
}

// 1. Token embedding lookup: FP16 [vocab, D] -> F32 [T, D]
kernel void pascal_embed_f16(
    device const half*  W    [[buffer(0)]],
    device const uint*  ids  [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant Push&      p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D = p.u0;
    uint T = p.u1;
    uint d = gid.x;
    uint t = gid.y;
    if (d >= D || t >= T) return;
    uint tok = ids[t];
    out[t * D + d] = float(W[tok * D + d]);
}

// 2. Pre-norm RMSNorm (FP32 weights, standard w, eps=1e-6)
kernel void pascal_rms_norm_f32(
    device const float* x    [[buffer(0)]],
    device const float* w    [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant Push&      p    [[buffer(3)]],
    uint t      [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint simd_l [[thread_index_in_simdgroup]],
    uint simd_g [[simdgroup_index_in_threadgroup]]
) {
    uint D = p.u0;
    uint T = p.u1;
    if (t >= T) return;
    float eps = as_type<float>(p.u2);
    device const float* xr = x + t * D;
    device float*       yr = out + t * D;

    float sum_sq = 0.0f;
    for (uint i = tid; i < D; i += 128) {
        float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sg[4];
    if (simd_l == 0) sg[simd_g] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sg[0] + sg[1] + sg[2] + sg[3];
    float inv_rms = rsqrt(total / float(D) + eps);
    for (uint i = tid; i < D; i += 128) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

// 3. Recurrence injection: u^(r) = (zero_h ? 0 : h^(r)) + alpha[r] * h0 + loop_embed[r]
kernel void pascal_recurrence_inject(
    device const float* h          [[buffer(0)]],
    device const float* h0         [[buffer(1)]],
    device const float* alpha      [[buffer(2)]],
    device const float* loop_embed [[buffer(3)]],
    device float*       out        [[buffer(4)]],
    constant Push&      p          [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D = p.u0;
    uint T = p.u1;
    uint r = p.u2;
    uint zero_h = p.u3;
    uint d = gid.x;
    uint t = gid.y;
    if (d >= D || t >= T) return;
    uint idx = t * D + d;
    float base = zero_h ? 0.0f : h[idx];
    out[idx] = base + alpha[r] * h0[idx] + loop_embed[r * D + d];
}

// 4. Coalesced FP16 row-major matvec/GEMM: y[t, n] = (add ? y[t,n] : 0) + dot(W[n, :], x[t, :])
// Grid: (ceil(N/4), T, 1), threads: (128, 1, 1) -> 4 SIMD groups, 1 row per SIMD group.
kernel void pascal_matvec_f16(
    device const half*  W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant Push&      p [[buffer(3)]],
    uint2 tgp   [[threadgroup_position_in_grid]],
    uint simd_l [[thread_index_in_simdgroup]],
    uint simd_g [[simdgroup_index_in_threadgroup]]
) {
    uint N = p.u0;
    uint K = p.u1;
    uint T = p.u2;
    uint flags = p.u3;
    uint row = tgp.x * 4 + simd_g;
    uint t = tgp.y;
    if (row >= N || t >= T) return;

    device const half*  wr = W + row * K;
    device const float* xr = x + t * K;
    float acc = 0.0f;
    uint k4 = K / 4;
    device const half4*  w4 = (device const half4*)wr;
    device const float4* x4 = (device const float4*)xr;
    for (uint i = simd_l; i < k4; i += 32) {
        acc += dot(float4(w4[i]), x4[i]);
    }
    for (uint i = k4 * 4 + simd_l; i < K; i += 32) {
        acc += float(wr[i]) * xr[i];
    }
    acc = simd_sum(acc);
    if (simd_l == 0) {
        uint out_idx = t * N + row;
        if (flags & 1u) {
            y[out_idx] += acc;
        } else {
            y[out_idx] = acc;
        }
    }
}

// 4b. Weight-sharing small-batch FP16 GEMM for T <= 8 (reads each weight row ONCE from DRAM!)
// Grid: (ceil(N/4), 1, 1), threads: (128, 1, 1)
kernel void pascal_gemm_small_f16(
    device const half*  W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant Push&      p [[buffer(3)]],
    uint tgp_x  [[threadgroup_position_in_grid]],
    uint simd_l [[thread_index_in_simdgroup]],
    uint simd_g [[simdgroup_index_in_threadgroup]]
) {
    uint N = p.u0;
    uint K = p.u1;
    uint T = p.u2;
    uint flags = p.u3;
    uint row = tgp_x * 4 + simd_g;
    if (row >= N) return;

    device const half* wr = W + row * K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint k4 = K / 4;
    device const half4* w4 = (device const half4*)wr;
    for (uint i = simd_l; i < k4; i += 32) {
        float4 wv = float4(w4[i]);
        for (uint t = 0; t < T; ++t) {
            device const float4* x4 = (device const float4*)(x + t * K);
            acc[t] += dot(wv, x4[i]);
        }
    }
    for (uint i = k4 * 4 + simd_l; i < K; i += 32) {
        float wv = float(wr[i]);
        for (uint t = 0; t < T; ++t) {
            acc[t] += wv * x[t * K + i];
        }
    }
    for (uint t = 0; t < T; ++t) {
        float v = simd_sum(acc[t]);
        if (simd_l == 0) {
            uint out_idx = t * N + row;
            if (flags & 1u) {
                y[out_idx] += v;
            } else {
                y[out_idx] = v;
            }
        }
    }
}

// 5. NEOX RoPE on Q & K + store K, V into multi-slot FP16 KV caches
// Reads per-token position from pos_buf[t] and KV slot index from slot_buf[t].
// Grid: (max(q_heads, kv_heads), T, 1), threads: (head_dim/2, 1, 1)
kernel void pascal_qkv_rope_store_f16(
    device float*       q_buf    [[buffer(0)]],
    device float*       k_buf    [[buffer(1)]],
    device const float* v_buf    [[buffer(2)]],
    device half*        k_cache  [[buffer(3)]],
    device half*        v_cache  [[buffer(4)]],
    device const uint*  pos_buf  [[buffer(5)]],
    device const uint*  slot_buf [[buffer(6)]],
    constant Push&      p        [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    uint T = p.u1;
    uint q_heads = p.u2;
    uint kv_heads = p.u3;
    uint hd = p.u4;
    uint slots = p.u5;
    uint window = p.u6;
    float theta = as_type<float>(p.u7);

    uint h = tgp.x;
    uint t = tgp.y;
    if (t >= T) return;
    uint half_d = hd / 2;
    if (tid >= half_d) return;

    uint pos = pos_buf[t];
    uint slot_id = slot_buf[t];
    float inv_freq = pow(theta, -2.0f * float(tid) / float(hd));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    if (h < q_heads) {
        uint q_off = (t * q_heads + h) * hd;
        float q0 = q_buf[q_off + tid];
        float q1 = q_buf[q_off + tid + half_d];
        q_buf[q_off + tid]          = q0 * c - q1 * s;
        q_buf[q_off + tid + half_d] = q0 * s + q1 * c;
    }

    if (h < kv_heads) {
        uint k_off = (t * kv_heads + h) * hd;
        float k0 = k_buf[k_off + tid];
        float k1 = k_buf[k_off + tid + half_d];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;

        uint kv_pos = (window > 0) ? (pos % slots) : pos;
        uint kv_off = ((slot_id * kv_heads + h) * slots + kv_pos) * hd;
        k_cache[kv_off + tid]          = half(rk0);
        k_cache[kv_off + tid + half_d] = half(rk1);
        v_cache[kv_off + tid]          = half(v_buf[k_off + tid]);
        v_cache[kv_off + tid + half_d] = half(v_buf[k_off + tid + half_d]);
    }
}

// 6. Causal GQA Attention (sliding window or global, multi-slot via pos_buf[t] & slot_buf[t])
// Grid: (q_heads, T, 1), threads: (128, 1, 1) -> 1 thread per head_dim element (hd=128)
kernel void pascal_gqa_attn_f16(
    device const float* q_buf    [[buffer(0)]],
    device const half*  k_cache  [[buffer(1)]],
    device const half*  v_cache  [[buffer(2)]],
    device float*       out      [[buffer(3)]],
    device const uint*  pos_buf  [[buffer(4)]],
    device const uint*  slot_buf [[buffer(5)]],
    constant Push&      p        [[buffer(6)]],
    uint2 tgp   [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint simd_l [[thread_index_in_simdgroup]],
    uint simd_g [[simdgroup_index_in_threadgroup]]
) {
    uint T = p.u1;
    uint q_heads = p.u2;
    uint kv_heads = p.u3;
    uint hd = p.u4;
    uint slots = p.u5;
    uint window = p.u6;

    uint qh = tgp.x;
    uint t = tgp.y;
    if (qh >= q_heads || t >= T) return;

    uint kvh = qh / (q_heads / kv_heads);
    uint pos = pos_buf[t];
    uint slot_id = slot_buf[t];
    uint start_p = (window > 0 && pos >= window) ? (pos - window + 1) : 0;
    float scale = rsqrt(float(hd));

    float qv = (tid < hd) ? q_buf[(t * q_heads + qh) * hd + tid] : 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    threadgroup float sg[4];
    for (uint kp = start_p; kp <= pos; ++kp) {
        uint kv_pos = (window > 0) ? (kp % slots) : kp;
        uint kv_off = ((slot_id * kv_heads + kvh) * slots + kv_pos) * hd;
        float kv = (tid < hd) ? float(k_cache[kv_off + tid]) : 0.0f;
        float part = simd_sum(qv * kv);
        if (simd_l == 0) sg[simd_g] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (sg[0] + sg[1] + sg[2] + sg[3]) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vv = (tid < hd) ? float(v_cache[kv_off + tid]) : 0.0f;
        if (kp == start_p) {
            m_max = score;
            l_sum = 1.0f;
            acc = vv;
        } else {
            float new_max = max(m_max, score);
            float exp_old = exp(m_max - new_max);
            float exp_cur = exp(score - new_max);
            l_sum = l_sum * exp_old + exp_cur;
            acc = acc * exp_old + exp_cur * vv;
            m_max = new_max;
        }
    }

    if (tid < hd) {
        out[(t * q_heads + qh) * hd + tid] = acc / l_sum;
    }
}

// 7. Fused gate_up SwiGLU split: out[t, i] = silu(gu[t, i]) * gu[t, inter + i]
kernel void pascal_swiglu_split(
    device const float* gate_up [[buffer(0)]],
    device float*       out     [[buffer(1)]],
    constant Push&      p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint inter = p.u0;
    uint T = p.u1;
    uint i = gid.x;
    uint t = gid.y;
    if (i >= inter || t >= T) return;
    uint base = t * (2 * inter);
    float g = gate_up[base + i];
    float u = gate_up[base + inter + i];
    out[t * inter + i] = silu_f32(g) * u;
}

// 8. FP32 MoE Router: softmax(W_route @ x) -> top-2 indices + normalized weights
// Grid: (T, 1, 1), threads: (128, 1, 1)
kernel void pascal_moe_router_topk2(
    device const float* W_route [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device uint*        top_idx [[buffer(2)]],
    device float*       top_w   [[buffer(3)]],
    constant Push&      p       [[buffer(4)]],
    uint t      [[threadgroup_position_in_grid]],
    uint tid    [[thread_index_in_threadgroup]],
    uint simd_l [[thread_index_in_simdgroup]],
    uint simd_g [[simdgroup_index_in_threadgroup]]
) {
    uint E = p.u0;
    uint D = p.u1;
    uint T = p.u2;
    uint norm_topk = p.u3;
    if (t >= T) return;

    device const float* xr = x + t * D;
    threadgroup float logits[64];
    for (uint e = simd_g; e < E; e += 4) {
        device const float* wr = W_route + e * D;
        float acc = 0.0f;
        for (uint d = simd_l; d < D; d += 32) {
            acc += wr[d] * xr[d];
        }
        acc = simd_sum(acc);
        if (simd_l == 0) logits[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float mx = logits[0];
        for (uint e = 1; e < E; ++e) mx = max(mx, logits[e]);
        float sum_exp = 0.0f;
        for (uint e = 0; e < E; ++e) {
            logits[e] = exp(logits[e] - mx);
            sum_exp += logits[e];
        }
        float inv_s = 1.0f / sum_exp;
        for (uint e = 0; e < E; ++e) logits[e] *= inv_s;

        uint i0 = 0, i1 = 1;
        float v0 = -1.0f, v1 = -1.0f;
        for (uint e = 0; e < E; ++e) {
            float v = logits[e];
            if (v > v0) {
                v1 = v0; i1 = i0;
                v0 = v;  i0 = e;
            } else if (v > v1) {
                v1 = v;  i1 = e;
            }
        }
        if (norm_topk) {
            float s2 = v0 + v1;
            if (s2 > 0.0f) {
                v0 /= s2;
                v1 /= s2;
            }
        }
        top_idx[t * 2 + 0] = i0;
        top_idx[t * 2 + 1] = i1;
        top_w[t * 2 + 0] = v0;
        top_w[t * 2 + 1] = v1;
    }
}

// 9. Routed MoE gate_up + SwiGLU (pre-transposed W_gu: [E, 2*I, D] FP16)
// Grid: (ceil(I/4), T * 2, 1), threads: (128, 1, 1)
kernel void pascal_moe_gate_up_swiglu_f16(
    device const half*  W_gu    [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device const uint*  top_idx [[buffer(2)]],
    device float*       act     [[buffer(3)]],
    constant Push&      p       [[buffer(4)]],
    uint2 tgp   [[threadgroup_position_in_grid]],
    uint simd_l [[thread_index_in_simdgroup]],
    uint simd_g [[simdgroup_index_in_threadgroup]]
) {
    uint I = p.u0;
    uint D = p.u1;
    uint T = p.u2;
    uint i = tgp.x * 4 + simd_g;
    uint tk = tgp.y;
    uint t = tk / 2;
    if (i >= I || t >= T) return;

    uint e = top_idx[tk];
    device const half*  w_gate = W_gu + (e * (2 * I) + i) * D;
    device const half*  w_up   = W_gu + (e * (2 * I) + I + i) * D;
    device const float* xr     = x + t * D;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    uint d4 = D / 4;
    device const half4*  wg4 = (device const half4*)w_gate;
    device const half4*  wu4 = (device const half4*)w_up;
    device const float4* x4  = (device const float4*)xr;
    for (uint j = simd_l; j < d4; j += 32) {
        float4 xv = x4[j];
        g_acc += dot(float4(wg4[j]), xv);
        u_acc += dot(float4(wu4[j]), xv);
    }
    for (uint j = d4 * 4 + simd_l; j < D; j += 32) {
        float xv = xr[j];
        g_acc += float(w_gate[j]) * xv;
        u_acc += float(w_up[j]) * xv;
    }
    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (simd_l == 0) {
        act[tk * I + i] = silu_f32(g_acc) * u_acc;
    }
}

// 10. Routed MoE down_proj weighted sum + residual accumulate into y
// Pre-transposed W_down: [E, D, I] FP16
// Grid: (ceil(D/4), T, 1), threads: (128, 1, 1)
kernel void pascal_moe_down_accum_f16(
    device const half*  W_down  [[buffer(0)]],
    device const float* act     [[buffer(1)]],
    device const uint*  top_idx [[buffer(2)]],
    device const float* top_w   [[buffer(3)]],
    device float*       y       [[buffer(4)]],
    constant Push&      p       [[buffer(5)]],
    uint2 tgp   [[threadgroup_position_in_grid]],
    uint simd_l [[thread_index_in_simdgroup]],
    uint simd_g [[simdgroup_index_in_threadgroup]]
) {
    uint D = p.u0;
    uint I = p.u1;
    uint T = p.u2;
    uint row = tgp.x * 4 + simd_g;
    uint t = tgp.y;
    if (row >= D || t >= T) return;

    uint e0 = top_idx[t * 2 + 0];
    uint e1 = top_idx[t * 2 + 1];
    float w0 = top_w[t * 2 + 0];
    float w1 = top_w[t * 2 + 1];

    device const half*  wd0 = W_down + (e0 * D + row) * I;
    device const half*  wd1 = W_down + (e1 * D + row) * I;
    device const float* a0  = act + (t * 2 + 0) * I;
    device const float* a1  = act + (t * 2 + 1) * I;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint i4 = I / 4;
    device const half4*  wd0_4 = (device const half4*)wd0;
    device const half4*  wd1_4 = (device const half4*)wd1;
    device const float4* a0_4  = (device const float4*)a0;
    device const float4* a1_4  = (device const float4*)a1;
    for (uint j = simd_l; j < i4; j += 32) {
        acc0 += dot(float4(wd0_4[j]), a0_4[j]);
        acc1 += dot(float4(wd1_4[j]), a1_4[j]);
    }
    for (uint j = i4 * 4 + simd_l; j < I; j += 32) {
        acc0 += float(wd0[j]) * a0[j];
        acc1 += float(wd1[j]) * a1[j];
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (simd_l == 0) {
        y[t * D + row] += w0 * acc0 + w1 * acc1;
    }
}

// 11. Batched greedy argmax over vocab
// Grid: (T, 1, 1), threads: (256, 1, 1)
kernel void pascal_argmax(
    device const float* logits  [[buffer(0)]],
    device uint*        tok_out [[buffer(1)]],
    constant Push&      p       [[buffer(2)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint V = p.u0;
    device const float* lr = logits + t * V;
    float best_v = -3.4e38f;
    uint best_i = 0;
    for (uint i = tid; i < V; i += 256) {
        float v = lr[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float vals[256];
    threadgroup uint  idxs[256];
    vals[tid] = best_v;
    idxs[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (vals[tid + stride] > vals[tid]) {
                vals[tid] = vals[tid + stride];
                idxs[tid] = idxs[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        tok_out[t] = idxs[0];
    }
}
