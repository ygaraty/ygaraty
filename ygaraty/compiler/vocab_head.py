"""Generate a resident BF16 vocabulary projection for Kyse's Metal backend."""
import argparse
from pathlib import Path


def render_vocab_head(width: int, vocab: int) -> str:
    if width <= 0 or width % 128 or vocab <= 0 or vocab % 8:
        raise ValueError("Expected width divisible by 128 and vocabulary divisible by 8")
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void vocab_head_{width}_{vocab}(
    device const ushort4 *weights [[buffer(0)]],
    device const float4 *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
    constexpr uint stride = {width // 4};
    uint row = group * 8 + 2 * simd;
    device const ushort4 *w = weights + row * stride;
    float a = 0, b = 0;
    #pragma clang loop unroll(full)
    for (uint i = lane; i < stride; i += 32) {{
        float4 v = x[i];
        a += dot(as_type<float4>(uint4(w[i]) << 16), v);
        b += dot(as_type<float4>(uint4(w[stride+i]) << 16), v);
    }}
    a = simd_sum(a);
    b = simd_sum(b);
    if (lane == 0) {{ out[row] = a; out[row+1] = b; }}
}}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render_vocab_head(1024, 248320))
