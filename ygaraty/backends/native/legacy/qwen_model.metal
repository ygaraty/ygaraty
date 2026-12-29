kernel void embed_tokens(device const ushort *weights, device const uint *ids,
                         device float *rows, uint i [[thread_position_in_grid]]) {
    rows[i] = as_type<float>(uint(weights[ids[i / 1024] * 1024 + i % 1024]) << 16);
}

// Unsigned rank preserves FP32 ordering, treats signed zeros as equal, and
// ignores NaNs after position zero, matching the host's strict greater-than scan.
inline uint logit_rank(uint bits) {
    uint magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0;
    if (magnitude == 0) return 0x80000000u;
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

inline uint2 winning_logit(uint2 a, uint2 b) {
    return (b.x > a.x || (b.x == a.x && b.y < a.y)) ? b : a;
}

inline uint2 reduce_winner(uint2 pair) {
    uint rank = simd_max(pair.x);
    return uint2(rank, simd_min(pair.x == rank ? pair.y : 0xffffffffu));
}

kernel void argmax_tiles(device const uint *logits, device uint2 *partial,
                         uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint2 best = uint2(0, 0xffffffffu);
    for (uint i = group * 1024 + lane; i < min((group + 1) * 1024u, 248320u); i += 32)
        best = winning_logit(best, uint2(logit_rank(logits[i]), i));
    best = reduce_winner(best);
    if (lane == 0) partial[group] = best;
}

kernel void argmax_token(device const uint2 *partial, device const uint *logits, device uint *token,
                         uint lane [[thread_index_in_threadgroup]]) {
    uint2 best = uint2(0, 0xffffffffu);
    for (uint i = lane; i < (248320u + 1023) / 1024; i += 32)
        best = winning_logit(best, partial[i]);
    best = reduce_winner(best);
    if (lane == 0) token[0] = logit_rank(logits[0]) == 0 ? 0 : best.y;
}
