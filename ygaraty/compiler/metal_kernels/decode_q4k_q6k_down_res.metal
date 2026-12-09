#include <metal_stdlib>
using namespace metal;

// Parameterized fused Q4_K / Q6_K down-projection + residual add.
// Works across 0.8B, s5-nano, 9B, and 27B via push constants.
struct DownResPush {
    uint layer;
    uint in_dim;
    uint out_dim;
    uint _pad;
};

inline float q6k_dot(device const uchar *b, device const float4 *x, uint lane8) {
    float scale = float(*reinterpret_cast<device const half *>(b + 208));
    device const char *s = reinterpret_cast<device const char *>(b + 192);
    float sum = 0.0f;
    for (uint h = 0; h < 2u; ++h) {
        uchar4 hi = *reinterpret_cast<device const packed_uchar4 *>(b + 128 + 32 * h + 4 * lane8);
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

inline float q4k_dot(device const uchar *b, device const float4 *x, uint lane8) {
    device const half *d = reinterpret_cast<device const half *>(b);
    device const uchar *s = b + 4;
    float d0 = float(d[0]), d1 = float(d[1]);
    float sum = 0.0f;
    for (uint j = 0; j < 8u; ++j) {
        uint sc = j < 4 ? (s[j] & 63u) : ((s[j + 4] & 15u) | ((s[j - 4] >> 6) << 4));
        uint mn = j < 4 ? (s[j + 4] & 63u) : ((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
        uchar4 packed = *reinterpret_cast<device const packed_uchar4 *>(b + 16 + 32 * (j / 2) + 4 * lane8);
        float4 q = float4((packed >> (4 * (j % 2))) & 15u);
        sum += dot(q * (d0 * float(sc)) - (d1 * float(mn)), x[8u * j + lane8]);
    }
    return sum;
}

kernel void q6k_down_res(
    device const uchar *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *residual [[buffer(2)]],
    constant DownResPush &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = 4u * group + simd;
    if (row >= p.out_dim) return;
    uint k_blocks = p.in_dim / 256u;
    uint lane8 = lane & 7u;
    float acc = 0.0f;
    for (uint k = lane >> 3; k < k_blocks; k += 4u)
        acc += q6k_dot(weights + (row * k_blocks + k) * 210u, x + 64u * k, lane8);
    float value = simd_sum(acc);
    if (lane == 0u) residual[row] += value;
}

kernel void q4k_down_res(
    device const uchar *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *residual [[buffer(2)]],
    constant DownResPush &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = 4u * group + simd;
    if (row >= p.out_dim) return;
    uint k_blocks = p.in_dim / 256u;
    uint lane8 = lane & 7u;
    float acc = 0.0f;
    for (uint k = lane >> 3; k < k_blocks; k += 4u)
        acc += q4k_dot(weights + (row * k_blocks + k) * 144u, x + 64u * k, lane8);
    float value = simd_sum(acc);
    if (lane == 0u) residual[row] += value;
}
