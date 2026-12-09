#include <metal_stdlib>
using namespace metal;

// Parameterized fused Q4_K gate+up+SwiGLU kernel with zero dead gate_out write.
// Works for 0.8B (H=1024), s5-nano (H=2560), 9B (H=4096), and 27B (H=5120).
struct GateUpPush {
    uint layer;
    uint hidden;
    uint intermediate;
    uint _pad;
};

inline float4 q4k_sub_vals(device const uchar *block, uint sub, uint lane8) {
    device const uchar *s = block + 4;
    uint sc = sub < 4 ? (s[sub] & 63u) : ((s[sub + 4] & 15u) | ((s[sub - 4] >> 6) << 4));
    uint mn = sub < 4 ? (s[sub + 4] & 63u) : ((s[sub + 4] >> 4) | ((s[sub] >> 6) << 4));
    device const half *d = reinterpret_cast<device const half *>(block);
    uchar4 q = *reinterpret_cast<device const packed_uchar4 *>(block + 16 + (sub / 2) * 32 + 4 * lane8);
    return float4((q >> (4 * (sub % 2))) & 15u) * (float(d[0]) * float(sc)) - (float(d[1]) * float(mn));
}

kernel void q4k_gate_up_swiglu(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device const float4 *x [[buffer(2)]],
    device float *hidden_out [[buffer(3)]],
    constant GateUpPush &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = 4u * group + simd;
    if (row >= p.intermediate) return;
    uint k_blocks = p.hidden / 256u;
    uint lane8 = lane & 7u;
    float2 sum = float2(0.0f);
    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        uint offset = (row * k_blocks + k) * 144u;
        for (uint sub = 0; sub < 8u; ++sub) {
            float4 input = x[64u * k + 8u * sub + lane8];
            sum += float2(
                dot(q4k_sub_vals(gate + offset, sub, lane8), input),
                dot(q4k_sub_vals(up + offset, sub, lane8), input)
            );
        }
    }
    float2 gu = simd_sum(sum);
    if (lane == 0u) {
        hidden_out[row] = (gu.x / (1.0f + exp(-gu.x))) * gu.y;
    }
}
