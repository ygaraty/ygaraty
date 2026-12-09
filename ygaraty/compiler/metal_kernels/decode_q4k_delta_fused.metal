#include <metal_stdlib>
using namespace metal;

// Parameterized fused Q4_K DeltaNet projection: computes attn_qkv, attn_gate,
// ssm_alpha, and ssm_beta from a single normalized activation vector x in one
// GPU dispatch. Works for qwen3.5-0.8b (H=1024), s5-nano (H=2560),
// qwen3.5-9b (H=4096), and qwen3.8-27b (H=5120) via push constants.
struct DeltaFusedPush {
    uint layer;
    uint hidden;
    uint conv_dim;
    uint val_dim;
    uint vh;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float q4k_block_dot(device const uchar *b, device const float4 *x, uint lane8) {
    device const half *d = reinterpret_cast<device const half *>(b);
    device const uchar *s = b + 4;
    float d0 = float(d[0]), d1 = float(d[1]);
    float sum = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        uint sc = j < 4 ? (s[j] & 63u) : ((s[j + 4] & 15u) | ((s[j - 4] >> 6) << 4));
        uint mn = j < 4 ? (s[j + 4] & 63u) : ((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
        uchar4 packed = *reinterpret_cast<device const packed_uchar4 *>(b + 16 + 32 * (j / 2) + 4 * lane8);
        float4 q = float4((packed >> (4 * (j % 2))) & 15u);
        sum += dot(q * (d0 * float(sc)) - (d1 * float(mn)), x[8 * j + lane8]);
    }
    return sum;
}

kernel void q4k_delta_fused(
    device const float4 *x [[buffer(0)]],
    device float *out [[buffer(1)]],
    device const uchar *w_qkv [[buffer(2)]],
    device const uchar *w_gate [[buffer(3)]],
    device const uchar *w_alpha [[buffer(4)]],
    device const uchar *w_beta [[buffer(5)]],
    constant DeltaFusedPush &p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = 4u * group + simd;
    uint total = p.conv_dim + p.val_dim + 2u * p.vh;
    if (row >= total) return;

    device const uchar *w = w_qkv;
    uint local_row = row;
    if (row >= p.conv_dim + p.val_dim + p.vh) {
        w = w_beta;
        local_row = row - (p.conv_dim + p.val_dim + p.vh);
    } else if (row >= p.conv_dim + p.val_dim) {
        w = w_alpha;
        local_row = row - (p.conv_dim + p.val_dim);
    } else if (row >= p.conv_dim) {
        w = w_gate;
        local_row = row - p.conv_dim;
    }

    uint k_blocks = p.hidden / 256u;
    uint lane8 = lane & 7u;
    float acc = 0.0f;
    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        acc += q4k_block_dot(w + (local_row * k_blocks + k) * 144u, x + 64u * k, lane8);
    }
    float val = simd_sum(acc);
    if (lane == 0u) out[row] = val;
}
