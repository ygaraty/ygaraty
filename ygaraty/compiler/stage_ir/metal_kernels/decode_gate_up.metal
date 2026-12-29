kernel void q4_gate_up_4096(
    device const ushort *gate [[buffer(0)]], device const ushort *up [[buffer(1)]],
    device const float4 *x [[buffer(2)]], device float *gate_out [[buffer(3)]],
    device float *hidden [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]) {
    const uint part = lane % 4;
    for (uint r = simd_id; r < 4; r += 128 / width) {
        uint row = group * 4 + r;
        float2 acc = 0;
        for (uint block = lane / 4; block < 128; block += width / 4) {
            uint offset = (row * 128 + block) * 9;
            float4 x0 = x[8 * block + part], x1 = x[8 * block + part + 4];
            acc += float2(block_dot(gate + offset, part, x0, x1),
                          block_dot(up + offset, part, x0, x1));
        }
        float2 gu = simd_sum(acc);
        if (lane == 0) {
            gate_out[row] = gu.x;
            hidden[row] = (gu.x / (1.0f + exp(-gu.x))) * gu.y;
        }
    }
}
