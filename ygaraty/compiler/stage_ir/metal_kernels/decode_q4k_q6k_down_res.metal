#include <metal_stdlib>
using namespace metal;

// Parameterized fused Q4_K / Q5_K / Q6_K down-projection + residual add with
// 2-rows/SIMD (8 rows/threadgroup) register reuse of activation loads.
struct DownResPush {
    uint layer;
    uint in_dim;
    uint out_dim;
    uint input_stride; // floats between prompt rows
};

inline float2 q6k_dot2(device const uchar *b0, device const uchar *b1, device const float4 *x, uint lane8) {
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
            float4 vx0 = x[32u * h + 8u * c + lane8];
            float4 vx1 = x[32u * h + 8u * c + 16u + lane8];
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

inline float2 kquant_dot2(bool five_bit, device const uchar *b0, device const uchar *b1,
                          device const float4 *x, uint lane8) {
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
        float4 x0 = x[8u * j0 + lane8], x1 = x[8u * j1 + lane8];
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

kernel void q6k_down_res(
    device const uchar *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *residual [[buffer(2)]],
    constant DownResPush &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = 8u * group.x + 2u * simd;
    x += group.y * (p.input_stride / 4u);
    residual += group.y * p.out_dim;
    if (row0 >= p.out_dim) return;
    bool has_second = (row0 + 1u < p.out_dim);
    uint row1 = has_second ? (row0 + 1u) : row0;
    uint k_blocks = p.in_dim / 256u;
    uint lane8 = lane & 7u;
    float2 acc = float2(0.0f);
    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        acc += q6k_dot2(weights + ulong(row0 * k_blocks + k) * 210u,
                        weights + ulong(row1 * k_blocks + k) * 210u,
                        x + 64u * k, lane8);
    }
    float2 value = simd_sum(acc);
    if (lane == 0u) {
        residual[row0] += value.x;
        if (has_second) residual[row0 + 1u] += value.y;
    }
}

kernel void q4k_down_res(
    device const uchar *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *residual [[buffer(2)]],
    constant DownResPush &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = 8u * group.x + 2u * simd;
    x += group.y * (p.input_stride / 4u);
    residual += group.y * p.out_dim;
    if (row0 >= p.out_dim) return;
    bool has_second = (row0 + 1u < p.out_dim);
    uint row1 = has_second ? (row0 + 1u) : row0;
    uint k_blocks = p.in_dim / 256u;
    uint lane8 = lane & 7u;
    float2 acc = float2(0.0f);
    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        acc += kquant_dot2(false,
                           weights + ulong(row0 * k_blocks + k) * 144u,
                           weights + ulong(row1 * k_blocks + k) * 144u,
                           x + 64u * k, lane8);
    }
    float2 value = simd_sum(acc);
    if (lane == 0u) {
        residual[row0] += value.x;
        if (has_second) residual[row0 + 1u] += value.y;
    }
}

kernel void q5k_down_res(
    device const uchar *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *residual [[buffer(2)]],
    constant DownResPush &p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = 8u * group.x + 2u * simd;
    x += group.y * (p.input_stride / 4u);
    residual += group.y * p.out_dim;
    if (row0 >= p.out_dim) return;
    bool has_second = (row0 + 1u < p.out_dim);
    uint row1 = has_second ? (row0 + 1u) : row0;
    uint k_blocks = p.in_dim / 256u;
    uint lane8 = lane & 7u;
    float2 acc = float2(0.0f);
    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        acc += kquant_dot2(true,
                           weights + ulong(row0 * k_blocks + k) * 176u,
                           weights + ulong(row1 * k_blocks + k) * 176u,
                           x + 64u * k, lane8);
    }
    float2 value = simd_sum(acc);
    if (lane == 0u) {
        residual[row0] += value.x;
        if (has_second) residual[row0 + 1u] += value.y;
    }
}
