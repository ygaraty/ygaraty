"""Lower Qwen's BF16 gate/up reductions and SwiGLU epilogue to Metal.

One SIMD group owns each intermediate channel. Kyse supplies the existing
BF16 down-projection kernel as the second dispatch of the compiled MLP.
"""
import argparse
from pathlib import Path


def render_gate_up(model_width: int, hidden_width: int) -> str:
    if (type(model_width) is not int or type(hidden_width) is not int
            or model_width <= 0 or model_width % 4 or hidden_width <= 0):
        raise ValueError("Expected positive dimensions and vector-aligned K")
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void gate_up_{model_width}_{hidden_width}(
    device const ushort4 *gate [[buffer(0)]],
    device const ushort4 *up [[buffer(1)]],
    device const float4 *x [[buffer(2)]],
    device float *hidden [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {{
    const uint row = group * 8 + simd;
    if (row >= {hidden_width}) return;
    const uint stride = {model_width // 4};
    float g = 0, u = 0;
    for (uint i = lane; i < stride; i += 32) {{
        float4 activation = x[i];
        g += dot(as_type<float4>(uint4(gate[row * stride + i]) << 16), activation);
        u += dot(as_type<float4>(uint4(up[row * stride + i]) << 16), activation);
    }}
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0) hidden[row] = (g / (1.0f + exp(-g))) * u;
}}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render_gate_up(1024, 3584))
