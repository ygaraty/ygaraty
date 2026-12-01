#include <metal_stdlib>
using namespace metal;

// Eight lanes cover each 32-element sub-block. Four such teams in a SIMD
// group consume four consecutive GGML blocks from the same output row.
#if S5_Q6
constant uint block_bytes = 210;
inline float block_dot(device const uchar *b, device const float4 *x, uint i) {
    float scale = float(*reinterpret_cast<device const half *>(b + 208));
    device const char *s = reinterpret_cast<device const char *>(b + 192);
    float sum = 0;
    for (uint h = 0; h < 2; ++h) {
        uchar4 hi = *reinterpret_cast<device const packed_uchar4 *>(b + 128 + 32*h + 4*i);
        for (uint c = 0; c < 2; ++c) {
            uchar4 lo = *reinterpret_cast<device const packed_uchar4 *>(b + 64*h + 32*c + 4*i);
            float4 a = float4((lo & 15) | (((hi >> (2*c)) & 3) << 4)) - 32;
            float4 z = float4((lo >> 4) | (((hi >> (2*c+4)) & 3) << 4)) - 32;
            uint g = 8*h + 2*c + i/4;
            sum += float(s[g]) * dot(a, x[32*h+8*c+i])
                 + float(s[g+4]) * dot(z, x[32*h+8*c+16+i]);
        }
    }
    return scale * sum;
}
#else
constant uint block_bytes = 144;
inline float block_dot(device const uchar *b, device const float4 *x, uint i) {
    device const half *d = reinterpret_cast<device const half *>(b);
    device const uchar *s = b + 4;
    float sum = 0;
    for (uint j = 0; j < 8; ++j) {
        uint sc = j < 4 ? s[j] & 63 : (s[j+4] & 15) | ((s[j-4] >> 6) << 4);
        uint mn = j < 4 ? s[j+4] & 63 : (s[j+4] >> 4) | ((s[j] >> 6) << 4);
        uchar4 packed = *reinterpret_cast<device const packed_uchar4 *>(b + 16 + 32*(j/2) + 4*i);
        float4 q = float4((packed >> (4*(j%2))) & 15);
        sum += dot(q * (float(d[0])*sc) - (float(d[1])*mn), x[8*j+i]);
    }
    return sum;
}
#endif

kernel void S5_DOWN_ENTRY(device const uchar *weights [[buffer(0)]],
                          device const float4 *x [[buffer(1)]],
                          device float *residual [[buffer(2)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4*group + simd;
    float acc = 0;
    for (uint k = lane/8; k < 36; k += 4)
        acc += block_dot(weights + (row*36+k)*block_bytes, x + 64*k, lane%8);
    float value = simd_sum(acc);
    if (lane == 0) residual[row] += value;
}
