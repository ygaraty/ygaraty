// Each threadgroup consumes one activation row, accumulating the matching
// outputs together. The final 32 groups produce the two small projections.
kernel void q4_delta_shared_4096(
    device const ushort *qkv [[buffer(0)]], device const ushort *gate [[buffer(1)]],
    device const ushort *alpha [[buffer(2)]], device const ushort *beta [[buffer(3)]],
    device const float4 *x [[buffer(4)]], device float *big [[buffer(5)]],
    device float *z [[buffer(6)]], device float *ab [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]) {
    threadgroup float3 sums[128];
    const bool small = group >= 4096;
    const uint row = group % 4096;
    const uint part = tid % 4;
    float3 acc = 0;
    for (uint block = tid / 4; block < 128; block += 32) {
        uint offset = (row * 128 + block) * 9;
        float4 x0 = x[8 * block + part], x1 = x[8 * block + part + 4];
        if (small) {
            acc.x += block_dot(alpha + offset, part, x0, x1);
            acc.y += block_dot(beta + offset, part, x0, x1);
        } else {
            acc.x += block_dot(qkv + offset, part, x0, x1);
            acc.y += block_dot(qkv + 4096 * 128 * 9 + offset, part, x0, x1);
            acc.z += block_dot(gate + offset, part, x0, x1);
        }
    }
    float3 subtotal = simd_sum(acc);
    if (lane == 0) sums[simd_id] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float3 total = sums[0];
        for (uint i = 1; i < (128 + width - 1) / width; ++i) total += sums[i];
        if (small) {
            ab[row] = total.x;
            ab[32 + row] = total.y;
        } else {
            big[row] = total.x;
            big[4096 + row] = total.y;
            z[row] = total.z;
        }
    }
}
