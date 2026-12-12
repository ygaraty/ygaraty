#include <metal_stdlib>
using namespace metal;

// Parameterized fused Q4_K / Q5_K / Q6_K / Q8_0 DeltaNet & Full-Attention QKV decode projections,
// with folded RMSNorm (16-byte threadgroup reduction = 100% GPU occupancy) and 2-rows/SIMD register reuse.

struct DeltaFusedPush {
    uint layer;
    uint hidden;
    uint conv_dim;
    uint val_dim;
    uint vh;
    uint mixed_q5_q8;
    uint _pad1;
    uint _pad2;
};

struct AttnQkvFusedPush {
    uint layer;
    uint hidden;
    uint q_dim;
    uint kv_dim;
    uint kinds_mask;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float q6k_block_dot(device const uchar *b, device const float4 *x, uint lane8) {
    float scale = float(*reinterpret_cast<device const half *>(b + 208));
    device const char *s = reinterpret_cast<device const char *>(b + 192);
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 2u; ++h) {
        uchar4 hi = *reinterpret_cast<device const packed_uchar4 *>(b + 128 + 32 * h + 4 * lane8);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 2u; ++c) {
            uchar4 lo = *reinterpret_cast<device const packed_uchar4 *>(b + 64 * h + 32 * c + 4 * lane8);
            float4 a = float4((lo & 15u) | (((hi >> (2 * c)) & 3u) << 4)) - 32.0f;
            float4 z = float4((lo >> 4) | (((hi >> (2 * c + 4)) & 3u) << 4)) - 32.0f;
            uint g = 8u * h + 2u * c + (lane8 >> 2);
            sum += float(s[g]) * dot(a, x[32u * h + 8u * c + lane8])
                 + float(s[g + 4u]) * dot(z, x[32u * h + 8u * c + 16u + lane8]);
        }
    }
    return scale * sum;
}

inline float kquant_block_dot(bool five_bit, device const uchar *b, device const float4 *x, uint lane8) {
    device const half *d = reinterpret_cast<device const half *>(b);
    device const uchar *s = b + 4;
    float d0 = float(d[0]), d1 = float(d[1]);
    float sum = 0.0f;
    uchar4 high = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(b + 16 + 4 * lane8) : uchar4(0);
    #pragma clang loop unroll(full)
    for (uint pr = 0; pr < 4u; ++pr) {
        uint j0 = 2u * pr, j1 = j0 + 1u;
        uint sc0 = j0 < 4u ? (s[j0] & 63u) : ((s[j0 + 4u] & 15u) | ((s[j0 - 4u] >> 6u) << 4u));
        uint mn0 = j0 < 4u ? (s[j0 + 4u] & 63u) : ((s[j0 + 4u] >> 4u) | ((s[j0] >> 6u) << 4u));
        uint sc1 = j1 < 4u ? (s[j1] & 63u) : ((s[j1 + 4u] & 15u) | ((s[j1 - 4u] >> 6u) << 4u));
        uint mn1 = j1 < 4u ? (s[j1 + 4u] & 63u) : ((s[j1 + 4u] >> 4u) | ((s[j1] >> 6u) << 4u));
        uchar4 packed = *reinterpret_cast<device const packed_uchar4 *>(b + (five_bit ? 48u : 16u) + 32u * pr + 4u * lane8);
        uchar4 q0 = packed & 15u;
        uchar4 q1 = packed >> 4u;
        if (five_bit) {
            q0 |= ((high >> j0) & 1u) << 4u;
            q1 |= ((high >> j1) & 1u) << 4u;
        }
        float4 x0 = x[8u * j0 + lane8], x1 = x[8u * j1 + lane8];
        sum += (d0 * float(sc0)) * dot(float4(q0), x0) - (d1 * float(mn0)) * (x0.x + x0.y + x0.z + x0.w);
        sum += (d0 * float(sc1)) * dot(float4(q1), x1) - (d1 * float(mn1)) * (x1.x + x1.y + x1.z + x1.w);
    }
    return sum;
}

inline float4 load_scaled_x(device const float4 *x, device const float4 *w_norm, float inv_rms, uint idx) {
    return w_norm ? (x[idx] * (inv_rms * w_norm[idx])) : x[idx];
}

inline float2 q6k_2rows_l1(device const uchar *b0, device const uchar *b1,
                           device const float4 *x, device const float4 *w_norm, float inv_rms, uint x_base, uint lane8) {
    float scale0 = float(*reinterpret_cast<device const half *>(b0 + 208));
    float scale1 = float(*reinterpret_cast<device const half *>(b1 + 208));
    device const char *s0 = reinterpret_cast<device const char *>(b0 + 192);
    device const char *s1 = reinterpret_cast<device const char *>(b1 + 192);
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 2u; ++h) {
        uchar4 hi0 = *reinterpret_cast<device const packed_uchar4 *>(b0 + 128 + 32 * h + 4 * lane8);
        uchar4 hi1 = *reinterpret_cast<device const packed_uchar4 *>(b1 + 128 + 32 * h + 4 * lane8);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 2u; ++c) {
            uint idx0 = x_base + 32u * h + 8u * c + lane8;
            float4 vx0 = load_scaled_x(x, w_norm, inv_rms, idx0);
            float4 vx1 = load_scaled_x(x, w_norm, inv_rms, idx0 + 16u);
            uint g = 8u * h + 2u * c + (lane8 >> 2);

            uchar4 lo0 = *reinterpret_cast<device const packed_uchar4 *>(b0 + 64 * h + 32 * c + 4 * lane8);
            float4 a0 = float4((lo0 & 15u) | (((hi0 >> (2 * c)) & 3u) << 4)) - 32.0f;
            float4 z0 = float4((lo0 >> 4) | (((hi0 >> (2 * c + 4)) & 3u) << 4)) - 32.0f;
            sum0 += float(s0[g]) * dot(a0, vx0) + float(s0[g + 4u]) * dot(z0, vx1);

            uchar4 lo1 = *reinterpret_cast<device const packed_uchar4 *>(b1 + 64 * h + 32 * c + 4 * lane8);
            float4 a1 = float4((lo1 & 15u) | (((hi1 >> (2 * c)) & 3u) << 4)) - 32.0f;
            float4 z1 = float4((lo1 >> 4) | (((hi1 >> (2 * c + 4)) & 3u) << 4)) - 32.0f;
            sum1 += float(s1[g]) * dot(a1, vx0) + float(s1[g + 4u]) * dot(z1, vx1);
        }
    }
    return float2(scale0 * sum0, scale1 * sum1);
}

inline float2 kquant_2rows_l1(bool five_bit, device const uchar *b0, device const uchar *b1,
                              device const float4 *x, device const float4 *w_norm, float inv_rms, uint x_base, uint lane8) {
    device const half *dA = reinterpret_cast<device const half *>(b0);
    device const half *dB = reinterpret_cast<device const half *>(b1);
    device const uchar *sA = b0 + 4, *sB = b1 + 4;
    float dA0 = float(dA[0]), dA1 = float(dA[1]);
    float dB0 = float(dB[0]), dB1 = float(dB[1]);
    uchar4 highA = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(b0 + 16 + 4 * lane8) : uchar4(0);
    uchar4 highB = five_bit ? *reinterpret_cast<device const packed_uchar4 *>(b1 + 16 + 4 * lane8) : uchar4(0);
    uint qBase = five_bit ? 48u : 16u;
    float sum0 = 0.0f, sum1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint pr = 0; pr < 4u; ++pr) {
        uint j0 = 2u * pr, j1 = j0 + 1u;
        float4 x0 = load_scaled_x(x, w_norm, inv_rms, x_base + 8u * j0 + lane8);
        float4 x1 = load_scaled_x(x, w_norm, inv_rms, x_base + 8u * j1 + lane8);
        float xs0 = x0.x + x0.y + x0.z + x0.w, xs1 = x1.x + x1.y + x1.z + x1.w;

        uint scA0 = j0 < 4u ? (sA[j0] & 63u) : ((sA[j0 + 4u] & 15u) | ((sA[j0 - 4u] >> 6u) << 4u));
        uint mnA0 = j0 < 4u ? (sA[j0 + 4u] & 63u) : ((sA[j0 + 4u] >> 4u) | ((sA[j0] >> 6u) << 4u));
        uint scA1 = j1 < 4u ? (sA[j1] & 63u) : ((sA[j1 + 4u] & 15u) | ((sA[j1 - 4u] >> 6u) << 4u));
        uint mnA1 = j1 < 4u ? (sA[j1 + 4u] & 63u) : ((sA[j1 + 4u] >> 4u) | ((sA[j1] >> 6u) << 4u));
        uchar4 pkA = *reinterpret_cast<device const packed_uchar4 *>(b0 + qBase + 32u * pr + 4u * lane8);
        uchar4 qA0 = pkA & 15u, qA1 = pkA >> 4u;
        if (five_bit) {
            qA0 |= ((highA >> j0) & 1u) << 4u;
            qA1 |= ((highA >> j1) & 1u) << 4u;
        }
        sum0 += (dA0 * float(scA0)) * dot(float4(qA0), x0) - (dA1 * float(mnA0)) * xs0;
        sum0 += (dA0 * float(scA1)) * dot(float4(qA1), x1) - (dA1 * float(mnA1)) * xs1;

        uint scB0 = j0 < 4u ? (sB[j0] & 63u) : ((sB[j0 + 4u] & 15u) | ((sB[j0 - 4u] >> 6u) << 4u));
        uint mnB0 = j0 < 4u ? (sB[j0 + 4u] & 63u) : ((sB[j0 + 4u] >> 4u) | ((sB[j0] >> 6u) << 4u));
        uint scB1 = j1 < 4u ? (sB[j1] & 63u) : ((sB[j1 + 4u] & 15u) | ((sB[j1 - 4u] >> 6u) << 4u));
        uint mnB1 = j1 < 4u ? (sB[j1 + 4u] & 63u) : ((sB[j1 + 4u] >> 4u) | ((sB[j1] >> 6u) << 4u));
        uchar4 pkB = *reinterpret_cast<device const packed_uchar4 *>(b1 + qBase + 32u * pr + 4u * lane8);
        uchar4 qB0 = pkB & 15u, qB1 = pkB >> 4u;
        if (five_bit) {
            qB0 |= ((highB >> j0) & 1u) << 4u;
            qB1 |= ((highB >> j1) & 1u) << 4u;
        }
        sum1 += (dB0 * float(scB0)) * dot(float4(qB0), x0) - (dB1 * float(mnB0)) * xs0;
        sum1 += (dB0 * float(scB1)) * dot(float4(qB1), x1) - (dB1 * float(mnB1)) * xs1;
    }
    return float2(sum0, sum1);
}

inline float2 eval_2rows_l1(uint qcode, device const uchar *w, uint local_row, bool has_second,
                            uint hidden, device const float4 *x, device const float4 *w_norm, float inv_rms, uint lane) {
    uint k_blocks = hidden / 256u;
    uint lane8 = lane & 7u;
    float2 acc = float2(0.0f);
    uint r1 = has_second ? (local_row + 1u) : local_row;
    if (qcode == 3u) {
        uint blocks = hidden / 32u;
        for (uint k = lane; k < blocks; k += 32u) {
            device const uchar *b0 = w + ulong(local_row * blocks + k) * 34u;
            device const uchar *b1 = w + ulong(r1 * blocks + k) * 34u;
            device const char *q0 = reinterpret_cast<device const char *>(b0 + 2);
            device const char *q1 = reinterpret_cast<device const char *>(b1 + 2);
            float sc0 = float(*reinterpret_cast<device const half *>(b0));
            float sc1 = float(*reinterpret_cast<device const half *>(b1));
            float s0 = 0.0f, s1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                float4 xv = load_scaled_x(x, w_norm, inv_rms, 8u * k + i);
                s0 += dot(float4(*reinterpret_cast<device const packed_char4 *>(q0 + 4u * i)), xv);
                s1 += dot(float4(*reinterpret_cast<device const packed_char4 *>(q1 + 4u * i)), xv);
            }
            acc += float2(sc0 * s0, sc1 * s1);
        }
    } else if (qcode == 2u) {
        for (uint k = lane >> 3; k < k_blocks; k += 4u) {
            acc += q6k_2rows_l1(w + ulong(local_row * k_blocks + k) * 210u,
                                w + ulong(r1 * k_blocks + k) * 210u,
                                x, w_norm, inv_rms, 64u * k, lane8);
        }
    } else {
        bool five = (qcode == 1u);
        uint blk_b = five ? 176u : 144u;
        for (uint k = lane >> 3; k < k_blocks; k += 4u) {
            acc += kquant_2rows_l1(five,
                                   w + ulong(local_row * k_blocks + k) * blk_b,
                                   w + ulong(r1 * k_blocks + k) * blk_b,
                                   x, w_norm, inv_rms, 64u * k, lane8);
        }
    }
    return simd_sum(acc);
}

kernel void q4k_delta_fused(
    device const float4 *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    device const uchar *w_qkv [[buffer(2)]],
    device const uchar *w_gate [[buffer(3)]],
    device const uchar *w_alpha [[buffer(4)]],
    device const uchar *w_beta [[buffer(5)]],
    constant DeltaFusedPush &p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = 4u * group + simd;
    uint total = p.conv_dim + p.val_dim + 2u * p.vh;
    if (row >= total) return;

    device const uchar *w = w_qkv;
    uint local_row = row;
    if (row >= p.conv_dim + p.val_dim + p.vh) {
        w = w_beta;
        local_row = row - (p.conv_dim + p.val_dim + p.vh);
    } else if (row >= p.conv_dim + p.val_dim) {
        w = w_alpha;
        local_row = row - (p.conv_dim + p.val_dim);
    } else if (row >= p.conv_dim) {
        w = w_gate;
        local_row = row - p.conv_dim;
    }

    uint k_blocks = p.hidden / 256u;
    uint lane8 = lane & 7u;
    float acc = 0.0f;
    if (p.mixed_q5_q8 == 1u && row >= p.conv_dim + p.val_dim) {
        uint blocks = p.hidden / 32u;
        for (uint k = lane; k < blocks; k += 32u) {
            device const uchar *b = w + (local_row * blocks + k) * 34u;
            device const char *q = reinterpret_cast<device const char *>(b + 2);
            float scale = float(*reinterpret_cast<device const half *>(b));
            float sum = 0.0f;
            for (uint i = 0; i < 8u; ++i) {
                char4 qv = *reinterpret_cast<device const packed_char4 *>(q + 4u * i);
                sum += dot(float4(qv), x[8u * k + i]);
            }
            acc += scale * sum;
        }
    } else if (p.mixed_q5_q8 == 2u && row < p.conv_dim) {
        for (uint k = lane >> 3; k < k_blocks; k += 4u) {
            acc += q6k_block_dot(w + ulong(local_row * k_blocks + k) * 210u, x + 64u * k, lane8);
        }
    } else {
        bool five_bit = (p.mixed_q5_q8 == 1u) && row < p.conv_dim;
        uint block_bytes = five_bit ? 176u : 144u;
        for (uint k = lane >> 3; k < k_blocks; k += 4u) {
            acc += kquant_block_dot(five_bit, w + ulong(local_row * k_blocks + k) * block_bytes, x + 64u * k, lane8);
        }
    }
    float val = simd_sum(acc);
    if (lane == 0u) out[row] = val;
}

kernel void q4k_norm_delta_fused(
    device const float4 *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    device const uchar *w_qkv [[buffer(2)]],
    device const uchar *w_gate [[buffer(3)]],
    device const uchar *w_alpha [[buffer(4)]],
    device const uchar *w_beta [[buffer(5)]],
    device const float4 *w_norm [[buffer(6)]],
    constant DeltaFusedPush &p [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_sq[4];
    uint hidden4 = p.hidden / 4u;
    float sq = 0.0f;
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 v = x[i];
        sq += dot(v, v);
    }
    float s_part = simd_sum(sq);
    if (lane == 0u) sh_sq[simd] = s_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]) / float(p.hidden) + 1e-6f);

    uint row0 = 8u * group + 2u * simd;
    uint total = p.conv_dim + p.val_dim + 2u * p.vh;
    if (row0 >= total) return;

    device const uchar *w = w_qkv;
    uint local_row = row0;
    uint qcode = p.mixed_q5_q8 & 3u;
    uint seg_end = p.conv_dim;
    if (row0 >= p.conv_dim + p.val_dim + p.vh) {
        w = w_beta;
        local_row = row0 - (p.conv_dim + p.val_dim + p.vh);
        qcode = (p.mixed_q5_q8 >> 6u) & 3u;
        seg_end = total;
    } else if (row0 >= p.conv_dim + p.val_dim) {
        w = w_alpha;
        local_row = row0 - (p.conv_dim + p.val_dim);
        qcode = (p.mixed_q5_q8 >> 4u) & 3u;
        seg_end = p.conv_dim + p.val_dim + p.vh;
    } else if (row0 >= p.conv_dim) {
        w = w_gate;
        local_row = row0 - p.conv_dim;
        qcode = (p.mixed_q5_q8 >> 2u) & 3u;
        seg_end = p.conv_dim + p.val_dim;
    }
    bool has_second = (row0 + 1u < seg_end);
    float2 res = eval_2rows_l1(qcode, w, local_row, has_second, p.hidden, x, w_norm, inv_rms, lane);
    if (lane == 0u) {
        out[row0] = res.x;
        if (has_second) out[row0 + 1u] = res.y;
    }
}

kernel void q4k_attn_qkv_fused(
    device const float4 *h [[buffer(0)]],
    device float *out [[buffer(1)]],
    device const uchar *w_q [[buffer(2)]],
    device const uchar *w_k [[buffer(3)]],
    device const uchar *w_v [[buffer(4)]],
    constant AttnQkvFusedPush &p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = 8u * group + 2u * simd;
    uint total = p.q_dim + 2u * p.kv_dim;
    if (row0 >= total) return;

    device const uchar *w = w_q;
    uint local_row = row0;
    uint qcode = p.kinds_mask & 3u;
    uint seg_end = p.q_dim;
    if (row0 >= p.q_dim + p.kv_dim) {
        w = w_v;
        local_row = row0 - (p.q_dim + p.kv_dim);
        qcode = (p.kinds_mask >> 4u) & 3u;
        seg_end = total;
    } else if (row0 >= p.q_dim) {
        w = w_k;
        local_row = row0 - p.q_dim;
        qcode = (p.kinds_mask >> 2u) & 3u;
        seg_end = p.q_dim + p.kv_dim;
    }
    bool has_second = (row0 + 1u < seg_end);
    float2 res = eval_2rows_l1(qcode, w, local_row, has_second, p.hidden, h, nullptr, 1.0f, lane);
    if (lane == 0u) {
        out[row0] = res.x;
        if (has_second) out[row0 + 1u] = res.y;
    }
}

kernel void q4k_norm_attn_qkv_fused(
    device const float4 *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    device const uchar *w_q [[buffer(2)]],
    device const uchar *w_k [[buffer(3)]],
    device const uchar *w_v [[buffer(4)]],
    device const float4 *w_norm [[buffer(5)]],
    constant AttnQkvFusedPush &p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_sq[4];
    uint hidden4 = p.hidden / 4u;
    float sq = 0.0f;
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 v = x[i];
        sq += dot(v, v);
    }
    float s_part = simd_sum(sq);
    if (lane == 0u) sh_sq[simd] = s_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]) / float(p.hidden) + 1e-6f);

    uint row0 = 8u * group + 2u * simd;
    uint total = p.q_dim + 2u * p.kv_dim;
    if (row0 >= total) return;

    device const uchar *w = w_q;
    uint local_row = row0;
    uint qcode = p.kinds_mask & 3u;
    uint seg_end = p.q_dim;
    if (row0 >= p.q_dim + p.kv_dim) {
        w = w_v;
        local_row = row0 - (p.q_dim + p.kv_dim);
        qcode = (p.kinds_mask >> 4u) & 3u;
        seg_end = total;
    } else if (row0 >= p.q_dim) {
        w = w_k;
        local_row = row0 - p.q_dim;
        qcode = (p.kinds_mask >> 2u) & 3u;
        seg_end = p.q_dim + p.kv_dim;
    }
    bool has_second = (row0 + 1u < seg_end);
    float2 res = eval_2rows_l1(qcode, w, local_row, has_second, p.hidden, x, w_norm, inv_rms, lane);
    if (lane == 0u) {
        out[row0] = res.x;
        if (has_second) out[row0 + 1u] = res.y;
    }
}
