#include <metal_stdlib>
using namespace metal;

// Reductions use a partial sum per SIMD group. The second barrier allows
// the same scratch to be reused by the following reduction.
inline float group_total(float value, threadgroup float *partial, uint tid, uint threads) {
    float sum = simd_sum(value);
    if (tid % 32 == 0) partial[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = 0;
    for (uint i = 0; i < threads / 32; ++i) result += partial[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

kernel void normalize(device const float *x, device const float *scale,
                      device float *out, uint tid [[thread_index_in_threadgroup]],
                      uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[32];
    float sum = 0;
    for (uint i=tid; i<1024; i+=threads) sum += x[i]*x[i];
    float factor = rsqrt(group_total(sum,partial,tid,threads)/1024 + 1e-6f);
    for (uint i=tid; i<1024; i+=threads) out[i] = x[i]*factor*scale[i];
}

// Both projections land directly in the residual stream.
kernel void project_add(device const ushort4 *weights, device const float4 *x,
                        device float *residual, constant uint &stride,
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = group*8+simd;
    float sum = 0;
    for (uint i=lane; i<stride; i+=32)
        sum += dot(as_type<float4>(uint4(weights[row*stride+i]) << 16), x[i]);
    sum = simd_sum(sum);
    if (lane == 0) residual[row] += sum;
}
