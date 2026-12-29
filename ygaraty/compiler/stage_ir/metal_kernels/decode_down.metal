#include <metal_stdlib>
using namespace metal;

// 4096 output rows, each packed into BLOCK_COUNT Q4_0 blocks of 18 bytes.
// Four lanes consume one block. Each lane reuses four bytes for eight FMAs.
kernel void KERNEL_NAME(
    device const ushort *weights [[buffer(0)]],
    device const float4 *hidden [[buffer(1)]],
    device float *residual [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]) {
    threadgroup float sums[128];
    const uint part = tid % 4;
    float acc = 0;
    for (uint block = tid / 4; block < BLOCK_COUNT; block += 32) {
        device const ushort *p = weights + (row * BLOCK_COUNT + block) * 9;
        const float scale = float(as_type<half>(p[0]));
        uint lo = p[1 + 2 * part], hi = p[2 + 2 * part];
        uint4 bytes = uint4(lo, lo >> 8, hi, hi >> 8) & 255u;
        float4 low = float4(bytes & 15u) - 8.0f;
        float4 high = float4(bytes >> 4) - 8.0f;
        acc += scale * (dot(low, hidden[8 * block + part]) +
                        dot(high, hidden[8 * block + part + 4]));
    }
    float subtotal = simd_sum(acc);
    if (lane == 0) sums[simd_id] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = sums[0];
        for (uint i = 1; i < (128 + width - 1) / width; ++i) total += sums[i];
        residual[row] += total;
    }
}
