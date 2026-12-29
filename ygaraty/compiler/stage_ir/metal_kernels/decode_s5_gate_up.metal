#include <metal_stdlib>
using namespace metal;

// A 32-lane SIMD group computes one row of both Q4_K projections.
// Eight lanes load a full 32-element sub-block, sharing x across the two products.
inline float4 q4_values(device const uchar *block, uint sub, uint lane) {
    device const uchar *s = block + 4;
    uint sc = sub < 4 ? s[sub] & 63 : (s[sub+4] & 15) | ((s[sub-4] >> 6) << 4);
    uint mn = sub < 4 ? s[sub+4] & 63 : (s[sub+4] >> 4) | ((s[sub] >> 6) << 4);
    device const half *d = reinterpret_cast<device const half *>(block);
    uchar4 q = *reinterpret_cast<device const packed_uchar4 *>(block + 16 + (sub/2)*32 + 4*lane);
    return float4((q >> (4*(sub%2))) & 15) * (float(d[0])*sc) - (float(d[1])*mn);
}

kernel void s5_q4_gate_up(device const uchar *gate [[buffer(0)]],
                          device const uchar *up [[buffer(1)]],
                          device const float4 *x [[buffer(2)]],
                          device float *gate_out [[buffer(3)]],
                          device float *hidden [[buffer(4)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4*group + simd;
    float2 sum = 0;
    for (uint k = lane/8; k < 10; k += 4) {
        uint offset = (row*10+k)*144;
        for (uint sub = 0; sub < 8; ++sub) {
            float4 input = x[64*k+8*sub+lane%8];
            sum += float2(dot(q4_values(gate+offset, sub, lane%8), input),
                          dot(q4_values(up+offset, sub, lane%8), input));
        }
    }
    float2 gu = simd_sum(sum);
    if (lane == 0) {
        gate_out[row] = gu.x;
        hidden[row] = (gu.x / (1.0f + exp(-gu.x))) * gu.y;
    }
}
