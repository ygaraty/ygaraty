// One SIMD group projects a row of a BF16 Q/gate, K or V matrix.
kernel void attention_project(device const ushort4 *weights, device const float4 *x,
                              device float *out, uint group [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 8 + simd;
    float sum = 0;
    for (uint i = lane; i < 256; i += 32)
        sum += dot(as_type<float4>(uint4(weights[row*256+i]) << 16), x[i]);
    sum = simd_sum(sum);
    if (lane == 0) out[row] = sum;
}

// The Q projection interleaves one query vector and one output gate per head.
kernel void append_position(device float *queries, device const float *keys,
    device const float *values, device const float *qscale, device const float *kscale,
    device half *key_cache, device half *value_cache, constant uint &pos,
    uint head [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8], normalized[256];
    bool query = head < 8;
    uint base = query ? head * 512 : (head - 8) * 256;
    float x = query ? queries[base+i] : keys[base+i];
    float scale = query ? qscale[i] : kscale[i];
    float rms = rsqrt(group_total(x*x, partial, i, 256)/256 + 1e-6f);
    x *= rms * scale;
    normalized[i] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < 64) {
        float angle = float(pos) * precise::pow(1e7f, -float(i % 32)/32);
        float paired = normalized[i ^ 32] * precise::sin(angle);
        x = x * precise::cos(angle) + (i < 32 ? -paired : paired);
    }
    if (query) queries[base+i] = x;
    else {
        uint index = pos*512 + base+i;
        key_cache[index] = half(x);
        value_cache[index] = half(values[base+i]);
    }
}

// Each SIMD group computes a score for one cached token at a time.
// One thread per output channel then reduces all visible values.
kernel void grouped_attention(device const float *queries, device const half *keys,
    device const half *values, device float *all_scores, device float *mixed,
    constant uint &pos, constant uint &capacity, uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    device const float *q = queries + head * 512;
    uint kv = (head / 4)*256;
    device float *scores = all_scores + head*capacity;
    for (uint t = simd; t <= pos; t += 8) {
        float dot_product = 0;
        for (uint i = lane; i < 256; i += 32)
            dot_product += q[i] * float(keys[t*512+kv+i]);
        float score = simd_sum(dot_product) / 16;
        if (lane == 0) scores[t] = score;
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup float maxima[8], partial[8];
    float peak = -INFINITY;
    for (uint t = tid; t <= pos; t += 256) peak = max(peak, scores[t]);
    peak = simd_max(peak);
    if (lane == 0) maxima[simd] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g=0; g<8; ++g) peak = max(peak,maxima[g]);
    float mass = 0;
    for (uint t = tid; t <= pos; t += 256) {
        float weight = exp(scores[t]-peak);
        scores[t] = weight;
        mass += weight;
    }
    mass = group_total(mass, partial, tid, 256);
    threadgroup_barrier(mem_flags::mem_device);
    float value = 0;
    for (uint t=0; t<=pos; ++t) value += scores[t] * float(values[t*512+kv+tid]);
    mixed[head*256+tid] = (value/mass) / (1+exp(-q[256+tid]));
}
