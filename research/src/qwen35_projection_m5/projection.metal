#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// One threadgroup computes 32 prompt positions by 32 output channels.
// Each inner tile corresponds to one 32-element Q4_K scale group.
kernel void tensor_gate(device const uchar *weights [[buffer(0)]],
                        device const float *input [[buffer(1)]],
                        device float *output [[buffer(2)]],
                        uint2 tile [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint channels = 12288, hidden = 4096, edge = 32;
    threadgroup half x[edge * edge], w[edge * edge];
    using tile_tensor = tensor<threadgroup half, extents<int, edge, edge>, tensor_inline>;
    tile_tensor a(x, extents<int, edge, edge>()), b(w, extents<int, edge, edge>());
    constexpr auto desc = matmul2d_descriptor(edge, edge, edge, false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> multiply;
    auto acc = multiply.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    uint row = lane / 4, column = (lane % 4) * 8;
    uint token = tile.y * edge + row, channel = tile.x * edge + row;
    for (uint k = 0; k < hidden; k += edge) {
        device const uchar *block = weights + (channel * (hidden / 256) + k / 256) * 144;
        uint sub = (k / edge) % 8;
        device const uchar *s = block + 4;
        uint scale = sub < 4 ? s[sub] & 63 : (s[sub+4] & 15) | ((s[sub-4] >> 6) << 4);
        uint minval = sub < 4 ? s[sub+4] & 63 : (s[sub+4] >> 4) | ((s[sub] >> 6) << 4);
        float ds = float(*reinterpret_cast<device const half *>(block)) * scale;
        float dm = float(*reinterpret_cast<device const half *>(block + 2)) * minval;
        for (uint j = 0; j < 8; ++j) {
            uint quant = block[16 + (sub / 2) * 32 + column + j];
            uint q = (quant >> ((sub % 2) * 4)) & 15;
            w[row * edge + column + j] = half(ds * float(q) - dm);
            x[row * edge + column + j] = half(input[token * hidden + k + column + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device float, extents<int, channels, 512>, tensor_inline> result(output, extents<int, channels, 512>());
    auto dest = result.slice<edge, edge>(int(tile.x * edge), int(tile.y * edge));
    acc.store(dest);
}
