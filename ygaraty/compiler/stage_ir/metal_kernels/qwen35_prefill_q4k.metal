#include <metal_stdlib>
using namespace metal;

// Each threadgroup owns one output channel. Stage 1,024 unpacked weights
// at a time; all prompt positions use the same coefficients and scales.
kernel void q35_prefill_q4k(device const uchar *weights [[buffer(0)]],
                            device const float *input [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant uint *p [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint worker_index [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar4 quant[32 * 8];
    threadgroup float2 scales[32];
    float sum[16] = {};
    const uint cols = p[1], tokens = p[3];
    device const uchar *row = weights + ulong(group + p[4]) * p[2];
    for (uint base = 0; base < cols / 32; base += 32) {
        for (uint i = worker_index; i < 256; i += 128) {
            uint sub = base + i / 8;
            if (sub >= cols / 32) continue;
            uint s = sub % 8;
            device const uchar *block = row + (sub / 8) * 144;
            device const uchar *bits = block + 16 + (s / 2) * 32 + (i % 8) * 4;
            quant[i] = (uchar4(*reinterpret_cast<device const packed_uchar4 *>(bits))
                        >> (4 * (s % 2))) & 15;
            if (i % 8 == 0) {
                device const uchar *sc = block + 4;
                uint scale = s < 4 ? sc[s] & 63 : (sc[s+4] & 15) | ((sc[s-4] >> 6) << 4);
                uint minval = s < 4 ? sc[s+4] & 63 : (sc[s+4] >> 4) | ((sc[s] >> 6) << 4);
                device const half *d = reinterpret_cast<device const half *>(block);
                scales[i / 8] = float2(float(d[0]) * scale, float(d[1]) * minval);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base + lane < cols / 32) {
            float2 scale = scales[lane];
            for (uint t = simd; t < tokens; t += 4) {
                device const float4 *x = reinterpret_cast<device const float4 *>(
                    input + t * cols + (base + lane) * 32);
                float dot_q = 0, xsum = 0;
                for (uint j = 0; j < 8; ++j) {
                    float4 v = x[j];
                    dot_q += dot(float4(quant[lane * 8 + j]), v);
                    xsum += v.x + v.y + v.z + v.w;
                }
                sum[t / 4] += scale.x * dot_q - scale.y * xsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint t = simd; t < tokens; t += 4) {
        float v = simd_sum(sum[t / 4]);
        if (lane == 0) output[t * p[5] + group] = v;
    }
}
