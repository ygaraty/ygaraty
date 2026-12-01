"""Generate the BF16 shared-input DeltaNet projections for Qwen3.5-0.8B."""
import argparse
from pathlib import Path


def render_delta_projections() -> str:
    return """#include <metal_stdlib>
using namespace metal;

inline float dot4_bf16(ushort4 weights, float4 x) {
    return dot(as_type<float4>(uint4(weights) << 16), x);
}

kernel void delta_projections_1024(
    device const ushort4 *qkv [[buffer(0)]], device const ushort4 *z [[buffer(1)]],
    device const ushort4 *a [[buffer(2)]], device const ushort4 *b [[buffer(3)]],
    device float *out_qkv [[buffer(4)]], device float *out_z [[buffer(5)]],
    device float *out_a [[buffer(6)]], device float *out_b [[buffer(7)]],
    device const float4 *x [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 8 + simd;
    constexpr uint stride = 256;
    if (row < 2048) {
        device const ushort4 *q = qkv + row * stride;
        constexpr uint block = 2048 * stride;
        float q0 = 0, q1 = 0, q2 = 0, gate = 0;
        for (uint i = lane; i < stride; i += 32) {
            float4 v = x[i];
            q0 += dot4_bf16(q[i], v);
            q1 += dot4_bf16(q[block+i], v);
            q2 += dot4_bf16(q[2*block+i], v);
            gate += dot4_bf16(z[row*stride+i], v);
        }
        q0 = simd_sum(q0); q1 = simd_sum(q1); q2 = simd_sum(q2); gate = simd_sum(gate);
        if (lane == 0) {
            out_qkv[row] = q0; out_qkv[2048+row] = q1; out_qkv[4096+row] = q2;
            out_z[row] = gate;
        }
    } else {
        row -= 2048;
        float av = 0, bv = 0;
        for (uint i = lane; i < stride; i += 32) {
            float4 v = x[i];
            av += dot4_bf16(a[row*stride+i], v);
            bv += dot4_bf16(b[row*stride+i], v);
        }
        av = simd_sum(av); bv = simd_sum(bv);
        if (lane == 0) { out_a[row] = av; out_b[row] = bv; }
    }
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render_delta_projections())
