inline float block_dot(device const ushort *block, uint part, float4 x0, float4 x1) {
    uint a = block[1 + 2 * part], b = block[2 + 2 * part];
    uint4 bytes = uint4(a, a >> 8, b, b >> 8) & 255u;
    float4 low = float4(bytes & 15u) - 8.0f;
    float4 high = float4(bytes >> 4) - 8.0f;
    return float(as_type<half>(block[0])) * (dot(low, x0) + dot(high, x1));
}
