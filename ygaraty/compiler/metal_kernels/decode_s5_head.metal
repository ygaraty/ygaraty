#include <metal_stdlib>
using namespace metal;

// One SIMD group per vocabulary row. Each lane reuses one high byte
// for four weights in each 128-element half of a GGML Q6_K block.
kernel void s5_q6_head(device const uchar *weights [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *logits [[buffer(2)]],
                       constant uint *shape [[buffer(3)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = (group.x + group.z * 65535u) * 4u + simd;
    if (row >= shape[0]) return;
    device const uchar *base = weights + size_t(row) * 2100;
    float acc = 0;
    for (uint block = 0; block < 10; ++block, base += 210) {
        float scale = float(*reinterpret_cast<device const half *>(base + 208));
        device const char *sc = reinterpret_cast<device const char *>(base + 192);
        for (uint halfBlock = 0; halfBlock < 2; ++halfBlock) {
            uint q0 = base[64 * halfBlock + lane];
            uint q1 = base[64 * halfBlock + 32 + lane];
            uint high = base[128 + 32 * halfBlock + lane];
            device const float *v = x + 256 * block + 128 * halfBlock + lane;
            uint s = 8 * halfBlock + lane / 16;
            float dot = float(int((q0 & 15) | ((high & 3) << 4)) - 32) * sc[s] * v[0];
            dot += float(int((q1 & 15) | (((high >> 2) & 3) << 4)) - 32) * sc[s+2] * v[32];
            dot += float(int((q0 >> 4) | (((high >> 4) & 3) << 4)) - 32) * sc[s+4] * v[64];
            dot += float(int((q1 >> 4) | ((high >> 6) << 4)) - 32) * sc[s+6] * v[96];
            acc = fma(scale, dot, acc);
        }
    }
    float value = simd_sum(acc);
    if (lane == 0) logits[shape[9] + row] = value;
}
