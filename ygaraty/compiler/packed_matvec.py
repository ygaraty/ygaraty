"""Emit a one-token Metal projection over resident GGML Q4_0 weight blocks."""
import argparse
from pathlib import Path
from string import Template


def render_q4_0_matvec(rows: int, cols: int) -> str:
    if rows <= 0 or cols <= 0 or cols % 32:
        raise ValueError("Q4_0 requires positive dimensions and complete 32-value blocks")
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void q4_0_matvec(device const uchar *weights [[buffer(0)]],
                        device const float *input [[buffer(1)]],
                        device float *output [[buffer(2)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {{
    uint row = group * 4 + simd;
    if (row >= {rows}u) return;
    constexpr uint blocks = {cols // 32}u;
    device const uchar *base = weights + size_t(row) * blocks * 18;
    float acc = 0;
    // Sixteen lanes unpack a block. Each byte contributes to two dot products.
    for (uint b = lane / 16; b < blocks; b += 2) {{
        device const uchar *block = base + b * 18;
        float scale = float(as_type<half>(ushort(block[0] | (ushort(block[1]) << 8))));
        uint j = lane % 16, q = block[2 + j];
        float lo = (int(q & 15) - 8) * scale;
        float hi = (int(q >> 4) - 8) * scale;
        acc = fma(lo, input[b * 32 + j], acc);
        acc = fma(hi, input[b * 32 + j + 16], acc);
    }}
    float sum = simd_sum(acc);
    if (lane == 0) output[row] = sum;
}}
"""


# Two rows per workgroup; each row retains the generic matvec's 64-lane
# reduction order. Two consecutive GGML Q4_0 blocks occupy nine aligned words.
_ATTENTION_PROJECTION = Template("""
$bindings
var<workgroup> partial: array<$value_type,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let lane = tid & 63u;
    let row = group.x * 2u + tid / 64u;
    let blockByte = (lane / 32u) * 18u;
    let dataByte = blockByte + 2u + (lane & 15u);
    let shift = (dataByte & 3u) * 8u + ((lane & 31u) / 16u) * 4u;
    var acc = $zero;
    for (var pair = 0u; pair < 64u; pair++) {
        let base = row * 576u + pair * 9u;
$accumulate
    }
    partial[tid] = acc;
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) { partial[tid] += partial[tid + step]; }
        workgroupBarrier();
    }
    if (lane == 0u) $store
}
""")


def render_q4_0_attention_projection(*, residual: bool) -> str:
    """Lower the packed 4096-column query or residual output projection."""
    write = "+=" if residual else "="
    return _ATTENTION_PROJECTION.substitute(
        bindings="""@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;""",
        value_type="f32", zero="0.0",
        accumulate="""        let scale = unpack2x16float(weights[base + blockByte / 4u] >> ((blockByte & 3u) * 8u)).x;
        let nibble = (weights[base + dataByte / 4u] >> shift) & 15u;
        acc += (scale * (f32(nibble) - 8.0)) * input[pair * 64u + lane];""",
        store=f"{{ output[row] {write} partial[tid]; }}",
    )


def render_q4_0_query() -> str:
    return render_q4_0_attention_projection(residual=False)


def render_q4_0_attention_kv() -> str:
    """Accumulate K and V together from one resident FP32 activation."""
    return _ATTENTION_PROJECTION.substitute(
        bindings="""@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read> values: array<u32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> keyOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> valueOut: array<f32>;""",
        value_type="vec2<f32>", zero="vec2<f32>(0.0)",
        accumulate="""        let scaleWord = base + blockByte / 4u;
        let scaleShift = (blockByte & 3u) * 8u;
        let scale = vec2<f32>(unpack2x16float(keys[scaleWord] >> scaleShift).x,
                              unpack2x16float(values[scaleWord] >> scaleShift).x);
        let word = base + dataByte / 4u;
        let packed = vec2<u32>(keys[word], values[word]);
        let nibble = (packed >> vec2<u32>(shift)) & vec2<u32>(15u);
        acc += (scale * (vec2<f32>(nibble) - 8.0)) * input[pair * 64u + lane];""",
        store="""{
        keyOut[row] = partial[tid].x;
        valueOut[row] = partial[tid].y;
    }""",
    )


def render_q4_0_gate_up() -> str:
    """Emit the 4096-wide decode kernel consumed by the resident wgpu Metal device."""
    bindings = "\n".join(
        f"@group(0) @binding({i}) var<storage, {access}> {name}:array<{dtype}>;"
        for i, (name, dtype, access) in enumerate([
            ("gate", "u32", "read"), ("up", "u32", "read"), ("x", "f32", "read"),
            ("gateOut", "f32", "read_write"), ("hidden", "f32", "read_write"),
        ])
    )
    return bindings + """
var<workgroup> partial: array<vec2<f32>,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) tid:u32) {
    let lane = tid % 32u;
    let row = group.x * 4u + tid / 32u;
    let j = lane % 16u;
    var acc = vec2<f32>(0.0);
    for (var b = lane / 16u; b < 128u; b += 2u) {
        let base = (row * 128u + b) * 18u;
        let shift = (base & 2u) * 8u;
        let scale = vec2<f32>(unpack2x16float(gate[base/4u] >> shift).x,
                              unpack2x16float(up[base/4u] >> shift).x);
        let byte = base + 2u + j;
        let q = vec2<u32>(gate[byte/4u], up[byte/4u]) >> vec2<u32>((byte % 4u) * 8u);
        let lo = (vec2<f32>(q & vec2<u32>(15u)) - 8.0) * scale;
        let hi = (vec2<f32>((q >> vec2<u32>(4u)) & vec2<u32>(15u)) - 8.0) * scale;
        acc += lo * x[b * 32u + j] + hi * x[b * 32u + j + 16u];
    }
    partial[tid] = acc;
    workgroupBarrier();
    for (var step = 16u; step > 0u; step >>= 1u) {
        if (lane < step) { partial[tid] += partial[tid + step]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let gu = partial[tid];
        gateOut[row] = gu.x;
        hidden[row] = (gu.x / (1.0 + exp(-gu.x))) * gu.y;
    }
}
"""


def render_q4_0_prefill_gate_up() -> str:
    """Tile two Q4_0 output rows by four prompt tokens, preserving the 64-lane reduction."""
    return """
@group(0) @binding(0) var<storage, read> gate: array<u32>;
@group(0) @binding(1) var<storage, read> up: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> gateOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> hidden: array<f32>;
@group(0) @binding(5) var<uniform> shape: vec4<u32>;
var<workgroup> gates: array<vec4<f32>,128>;
var<workgroup> ups: array<vec4<f32>,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let lane = tid & 63u;
    let row = 2u * group.x + tid / 64u;
    let token = 4u * group.y;
    let blockByte = (lane / 32u) * 18u;
    let dataByte = blockByte + 2u + (lane & 15u);
    let shift = (dataByte & 3u) * 8u + ((lane & 31u) / 16u) * 4u;
    let offsets = min(vec4<u32>(token) + vec4<u32>(0,1,2,3), vec4<u32>(shape.x-1u)) * 4096u;
    var g = vec4<f32>(0.0);
    var u = vec4<f32>(0.0);
    for (var pair = 0u; pair < 64u; pair++) {
        let base = row * 576u + pair * 9u;
        let scaleWord = base + blockByte / 4u;
        let scaleShift = (blockByte & 3u) * 8u;
        let scale = vec2<f32>(unpack2x16float(gate[scaleWord] >> scaleShift).x,
                              unpack2x16float(up[scaleWord] >> scaleShift).x);
        let word = base + dataByte / 4u;
        let nibble = (vec2<u32>(gate[word],up[word]) >> vec2<u32>(shift)) & vec2<u32>(15u);
        let weight = scale * (vec2<f32>(nibble) - 8.0);
        let col = pair * 64u + lane;
        let activation = vec4<f32>(x[offsets.x+col],x[offsets.y+col],x[offsets.z+col],x[offsets.w+col]);
        g += weight.x * activation;
        u += weight.y * activation;
    }
    gates[tid] = g;
    ups[tid] = u;
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) {
            gates[tid] += gates[tid+step];
            ups[tid] += ups[tid+step];
        }
        workgroupBarrier();
    }
    if (lane < 4u && token+lane < shape.x) {
        let gateValue = gates[tid-lane][lane];
        let upValue = ups[tid-lane][lane];
        let index = (token+lane)*12288u + row;
        gateOut[index] = gateValue;
        hidden[index] = gateValue / (1.0 + exp(-gateValue)) * upValue;
    }
}
"""


def render_q4_0_prefill_down() -> str:
    """Project a batched 12,288-wide MLP activation back into the FP32 residual."""
    return """
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> residual: array<f32>;
@group(0) @binding(3) var<uniform> shape: vec4<u32>;
var<workgroup> partial: array<vec4<f32>,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let lane = tid & 63u;
    let row = group.x * 2u + tid / 64u;
    let token = group.y * 4u;
    let offsets = min(vec4<u32>(token) + vec4<u32>(0,1,2,3), vec4<u32>(shape.x-1u)) * 12288u;
    let blockByte = (lane / 32u) * 18u;
    let dataByte = blockByte + 2u + (lane & 15u);
    let shift = (dataByte & 3u) * 8u + ((lane & 31u) / 16u) * 4u;
    var acc = vec4<f32>(0.0);
    for (var pair = 0u; pair < 192u; pair++) {
        let base = row * 1728u + pair * 9u;
        let scale = unpack2x16float(weights[base + blockByte / 4u] >> ((blockByte & 3u) * 8u)).x;
        let nibble = (weights[base + dataByte / 4u] >> shift) & 15u;
        let weight = scale * (f32(nibble) - 8.0);
        let col = pair * 64u + lane;
        acc += weight * vec4<f32>(x[offsets.x+col],x[offsets.y+col],x[offsets.z+col],x[offsets.w+col]);
    }
    partial[tid] = acc;
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if (lane < step) { partial[tid] += partial[tid+step]; }
        workgroupBarrier();
    }
    if (lane < 4u && token+lane < shape.x) {
        residual[(token+lane)*4096u+row] += partial[tid-lane][lane];
    }
}
"""


def render_q4_0_down() -> str:
    return render_q4_0_residual(12288)


def render_q4_0_residual(input_width: int) -> str:
    """Lower a packed one-token matvec plus FP32 residual add for a fixed input width."""
    if type(input_width) is not int or input_width <= 0 or input_width % 32:
        raise ValueError("Expected complete 32-value Q4_0 blocks")
    return Template("""
@group(0) @binding(0) var<storage, read> weight: array<u32>;
@group(0) @binding(1) var<storage, read> hidden: array<f32>;
@group(0) @binding(2) var<storage, read_write> residual: array<f32>;
var<workgroup> partial: array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let row = group.x;
    let j = tid % 16u;
    var acc = 0.0;
    // Sixteen lanes unpack the two nibbles of a block; eight blocks run together.
    for (var b = tid / 16u; b < ${blocks}u; b += 8u) {
        let base = (row * ${blocks}u + b) * 18u;
        let scale = unpack2x16float(weight[base / 4u] >> ((base & 2u) * 8u)).x;
        let byte = base + 2u + j;
        let q = weight[byte / 4u] >> ((byte & 3u) * 8u);
        let lo = (f32(q & 15u) - 8.0) * scale;
        let hi = (f32((q >> 4u) & 15u) - 8.0) * scale;
        acc += lo * hidden[b * 32u + j] + hi * hidden[b * 32u + j + 16u];
    }
    partial[tid] = acc;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step >>= 1u) {
        if (tid < step) { partial[tid] += partial[tid + step]; }
        workgroupBarrier();
    }
    if (tid == 0u) { residual[row] += partial[0]; }
}
""").substitute(blocks=input_width // 32)


def render_q4_0_delta() -> str:
    """Emit the four shared-input projections in the pruned 9B DeltaNet block."""
    shader = []
    for i, name in enumerate(("qkv", "gate", "alpha", "beta")):
        shader.append(f"@group(0) @binding({i}) var<storage, read> {name}: array<u32>;")
        shader.append(f"""
fn unpack_{name}(base: u32, j: u32) -> vec2<f32> {{
    let scale = unpack2x16float({name}[base / 4u] >> ((base & 2u) * 8u)).x;
    let byte = base + 2u + j;
    let q = {name}[byte / 4u] >> ((byte & 3u) * 8u);
    return (vec2<f32>(f32(q & 15u), f32((q >> 4u) & 15u)) - 8.0) * scale;
}}
""")
    shader.append("""
@group(0) @binding(4) var<storage, read> x: array<f32>;
@group(0) @binding(5) var<storage, read_write> big: array<f32>;
@group(0) @binding(6) var<storage, read_write> z: array<f32>;
@group(0) @binding(7) var<storage, read_write> ab: array<f32>;
var<workgroup> partial: array<vec3<f32>,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let small = group.x >= 4096u;
    let row = group.x % 4096u;
    let j = tid % 16u;
    var acc = vec3<f32>(0.0);
    for (var b = tid / 16u; b < 128u; b += 8u) {
        let base = (row * 128u + b) * 18u;
        let input = vec2<f32>(x[b * 32u + j], x[b * 32u + j + 16u]);
        if (small) {
            acc.x += dot(unpack_alpha(base, j), input);
            acc.y += dot(unpack_beta(base, j), input);
        } else {
            acc.x += dot(unpack_qkv(base, j), input);
            acc.y += dot(unpack_qkv(base + 4096u * 2304u, j), input);
            acc.z += dot(unpack_gate(base, j), input);
        }
    }
    partial[tid] = acc;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step >>= 1u) {
        if (tid < step) { partial[tid] += partial[tid + step]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let v = partial[0];
        if (small) { ab[row] = v.x; ab[32u + row] = v.y; }
        else { big[row] = v.x; big[row + 4096u] = v.y; z[row] = v.z; }
    }
}
""")
    return "\n".join(shader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=int)
    parser.add_argument("cols", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render_q4_0_matvec(args.rows, args.cols))


def pruned_qwen_kernels(manifest, *, attention_group=False, prefill_gate_up=False, prefill_down=False):
    """WGSL candidates for the shared WebGPU stage selector."""
    config = manifest.get("config", {})
    if (manifest.get("plan") or {}).get("family") != "qwen35" or (
        config.get("hidden"), config.get("intermediate")
    ) != (4096, 12288):
        return {}
    packed = {name for layer in manifest.get("layers", [])
              for name, tensor in layer["tensors"].items() if tensor.get("kind") == "Q4_0"}
    candidates = [
        ("ffn_gate.weight", "q4GateUpShader", render_q4_0_gate_up),
        ("ffn_down.weight", "q4DownShader", render_q4_0_down),
        ("attn_qkv.weight", "q4DeltaShader", render_q4_0_delta),
        ("ssm_out.weight", "q4DeltaOutShader", lambda: render_q4_0_residual(4096)),
        ("attn_q.weight", "q4QueryShader", render_q4_0_query),
    ]
    if prefill_down:
        candidates.append(("ffn_down.weight", "q4PrefillDownShader", render_q4_0_prefill_down))
    if prefill_gate_up and "ffn_up.weight" in packed:
        candidates.append(("ffn_gate.weight", "q4PrefillGateUpShader", render_q4_0_prefill_gate_up))
    if attention_group:
        if "attn_v.weight" in packed:
            candidates.append(("attn_k.weight", "q4AttentionKvShader", render_q4_0_attention_kv))
        candidates.append(("attn_output.weight", "q4AttentionOutShader",
                           lambda: render_q4_0_attention_projection(residual=True)))
    return {field: render() for weight, field, render in candidates if weight in packed}
