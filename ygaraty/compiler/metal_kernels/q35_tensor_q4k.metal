#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Cooperative Metal tensor matmul for Q4_K (4), Q5_K (5), Q6_K (6), and Q8_0 (8).
// Push layout p[0..7]:
//   p[0] = rows, p[1] = cols, p[2] = weight_row_bytes, p[3] = tokens,
//   p[4] = row_base, p[5] = out_stride,
//   p[6] = flags (bit 0: accumulate residual; bit 1: input is half*),
//   p[7] = in_stride (0 -> cols)
template <uint Kind>
inline void unpack_subblock32(
    device const uchar *row_ptr,
    uint k,
    uint column,
    threadgroup half *w_row
) {
    if (Kind == 4u) {
        uint sub = (k >> 5u) & 7u;
        device const uchar *block = row_ptr + (k >> 8u) * 144u;
        device const uchar *s = block + 4;
        uint scale = sub < 4u ? (s[sub] & 63u) : ((s[sub + 4u] & 15u) | ((s[sub - 4u] >> 6u) << 4u));
        uint minval = sub < 4u ? (s[sub + 4u] & 63u) : ((s[sub + 4u] >> 4u) | ((s[sub] >> 6u) << 4u));
        float ds = float(*reinterpret_cast<device const half *>(block)) * float(scale);
        float dm = float(*reinterpret_cast<device const half *>(block + 2)) * float(minval);
        uint shift = (sub & 1u) * 4u;
        device const uchar *qs = block + 16u + (sub >> 1u) * 32u + column;
        uchar4 b0 = *reinterpret_cast<device const packed_uchar4 *>(qs);
        uchar4 b1 = *reinterpret_cast<device const packed_uchar4 *>(qs + 4u);
        ushort4 q0 = (ushort4(b0) >> shift) & 15u;
        ushort4 q1 = (ushort4(b1) >> shift) & 15u;
        *reinterpret_cast<threadgroup half4 *>(w_row + column) = half4(float4(q0) * ds - dm);
        *reinterpret_cast<threadgroup half4 *>(w_row + column + 4u) = half4(float4(q1) * ds - dm);
    } else if (Kind == 5u) {
        uint sub = (k >> 5u) & 7u;
        device const uchar *block = row_ptr + (k >> 8u) * 176u;
        device const uchar *s = block + 4;
        uint scale = sub < 4u ? (s[sub] & 63u) : ((s[sub + 4u] & 15u) | ((s[sub - 4u] >> 6u) << 4u));
        uint minval = sub < 4u ? (s[sub + 4u] & 63u) : ((s[sub + 4u] >> 4u) | ((s[sub] >> 6u) << 4u));
        float ds = float(*reinterpret_cast<device const half *>(block)) * float(scale);
        float dm = float(*reinterpret_cast<device const half *>(block + 2)) * float(minval);
        uint shift = (sub & 1u) * 4u;
        uchar4 qh0 = *reinterpret_cast<device const packed_uchar4 *>(block + 16u + column);
        uchar4 qh1 = *reinterpret_cast<device const packed_uchar4 *>(block + 20u + column);
        device const uchar *qs = block + 48u + (sub >> 1u) * 32u + column;
        uchar4 b0 = *reinterpret_cast<device const packed_uchar4 *>(qs);
        uchar4 b1 = *reinterpret_cast<device const packed_uchar4 *>(qs + 4u);
        ushort4 q0 = ((ushort4(b0) >> shift) & 15u) | (((ushort4(qh0) >> sub) & 1u) << 4u);
        ushort4 q1 = ((ushort4(b1) >> shift) & 15u) | (((ushort4(qh1) >> sub) & 1u) << 4u);
        *reinterpret_cast<threadgroup half4 *>(w_row + column) = half4(float4(q0) * ds - dm);
        *reinterpret_cast<threadgroup half4 *>(w_row + column + 4u) = half4(float4(q1) * ds - dm);
    } else if (Kind == 6u) {
        uint sub = (k >> 5u) & 7u;
        device const uchar *block = row_ptr + (k >> 8u) * 210u;
        float d = float(*reinterpret_cast<device const half *>(block + 208u));
        device const char *sc = reinterpret_cast<device const char *>(block + 192u);
        uint h = sub >> 2u;
        uint r = sub & 3u;
        uint c = r & 1u;
        uint nib_shift = (r >> 1u) * 4u;
        uint hi_shift = 2u * r;
        device const uchar *ql = block + 64u * h + 32u * c + column;
        device const uchar *qh = block + 128u + 32u * h + column;
        float scale = d * float(sc[2u * sub + (column >> 4u)]);
        uchar4 l0 = *reinterpret_cast<device const packed_uchar4 *>(ql);
        uchar4 l1 = *reinterpret_cast<device const packed_uchar4 *>(ql + 4u);
        uchar4 h0 = *reinterpret_cast<device const packed_uchar4 *>(qh);
        uchar4 h1 = *reinterpret_cast<device const packed_uchar4 *>(qh + 4u);
        ushort4 q0 = ((ushort4(l0) >> nib_shift) & 15u) | (((ushort4(h0) >> hi_shift) & 3u) << 4u);
        ushort4 q1 = ((ushort4(l1) >> nib_shift) & 15u) | (((ushort4(h1) >> hi_shift) & 3u) << 4u);
        *reinterpret_cast<threadgroup half4 *>(w_row + column) = half4((float4(q0) - 32.0f) * scale);
        *reinterpret_cast<threadgroup half4 *>(w_row + column + 4u) = half4((float4(q1) - 32.0f) * scale);
    } else {
        device const uchar *block = row_ptr + (k >> 5u) * 34u;
        float d = float(*reinterpret_cast<device const half *>(block));
        device const char *qs = reinterpret_cast<device const char *>(block + 2u + column);
        char4 q0 = *reinterpret_cast<device const packed_char4 *>(qs);
        char4 q1 = *reinterpret_cast<device const packed_char4 *>(qs + 4u);
        *reinterpret_cast<threadgroup half4 *>(w_row + column) = half4(float4(q0) * d);
        *reinterpret_cast<threadgroup half4 *>(w_row + column + 4u) = half4(float4(q1) * d);
    }
}

inline void load_x_subblock8(
    device const void *input,
    bool half_in,
    ulong elem_offset,
    threadgroup half *dst
) {
    if (half_in) {
        device const half4 *hp = reinterpret_cast<device const half4 *>(
            reinterpret_cast<device const half *>(input) + elem_offset);
        *reinterpret_cast<threadgroup half4 *>(dst) = hp[0];
        *reinterpret_cast<threadgroup half4 *>(dst + 4u) = hp[1];
    } else {
        device const float4 *fp = reinterpret_cast<device const float4 *>(
            reinterpret_cast<device const float *>(input) + elem_offset);
        *reinterpret_cast<threadgroup half4 *>(dst) = half4(fp[0]);
        *reinterpret_cast<threadgroup half4 *>(dst + 4u) = half4(fp[1]);
    }
}

template <uint Kind>
inline void run_tensor_tile(
    device const uchar *weights,
    device const void *input,
    device float *output,
    constant uint *p,
    uint2 tile,
    uint lane,
    threadgroup half *x,
    threadgroup half *w
) {
    constexpr uint edge = 32u;
    const uint cols = p[1], stride = p[5];
    const bool accumulate = (p[6] & 1u) != 0u, half_in = (p[6] & 2u) != 0u;
    const uint in_stride = p[7] ? p[7] : cols;
    using tile_tensor = tensor<threadgroup half, extents<int, edge, edge>, tensor_inline>;
    tile_tensor a(x, extents<int, edge, edge>()), b(w, extents<int, edge, edge>());
    constexpr auto desc = matmul2d_descriptor(edge, edge, edge, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> multiply;
    auto acc = multiply.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    tensor<device float, dextents<int, 2>, tensor_inline> result(
        output, dextents<int, 2>(stride, p[3]));
    auto dest = result.slice<edge, edge>(int(tile.x * edge), int(tile.y * edge));
    if (accumulate) {
        acc.load(dest);
    } else {
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    }

    uint row = lane / 4u, column = (lane % 4u) * 8u;
    uint token = tile.y * edge + row, channel = tile.x * edge + row;
    device const uchar *row_ptr = weights + ulong(channel + p[4]) * p[2];
    ulong in_base = ulong(token) * in_stride;

    for (uint k = 0; k < cols; k += edge) {
        unpack_subblock32<Kind>(row_ptr, k, column, w + row * edge);
        load_x_subblock8(input, half_in, in_base + k + column, x + row * edge + column);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(dest);
}

template <uint Kind>
inline void run_tensor_tile64(
    device const uchar *weights,
    device const void *input,
    device float *output,
    constant uint *p,
    uint2 tile,
    uint lane,
    threadgroup half *x,
    threadgroup half *w
) {
    constexpr uint edgeM = 64u, edgeN = 64u, edgeK = 32u;
    const uint cols = p[1], stride = p[5];
    const bool accumulate = (p[6] & 1u) != 0u, half_in = (p[6] & 2u) != 0u;
    const uint in_stride = p[7] ? p[7] : cols;
    tensor<threadgroup half, extents<int, edgeK, edgeM>, tensor_inline> a(
        x, extents<int, edgeK, edgeM>());
    tensor<threadgroup half, extents<int, edgeK, edgeN>, tensor_inline> b(
        w, extents<int, edgeK, edgeN>());
    constexpr auto desc = matmul2d_descriptor(edgeM, edgeN, edgeK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> multiply;
    auto acc = multiply.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    tensor<device float, dextents<int, 2>, tensor_inline> result(
        output, dextents<int, 2>(stride, p[3]));
    auto dest = result.slice<edgeN, edgeM>(int(tile.x * edgeN), int(tile.y * edgeM));
    if (accumulate) {
        acc.load(dest);
    } else {
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    }

    uint r0 = lane / 4u, r1 = r0 + 32u, column = (lane % 4u) * 8u;
    uint tok0 = tile.y * edgeM + r0, tok1 = tok0 + 32u;
    uint ch0 = tile.x * edgeN + r0, ch1 = ch0 + 32u;
    device const uchar *w_ptr0 = weights + ulong(ch0 + p[4]) * p[2];
    device const uchar *w_ptr1 = weights + ulong(ch1 + p[4]) * p[2];
    ulong in_base0 = ulong(tok0) * in_stride, in_base1 = ulong(tok1) * in_stride;

    for (uint k = 0; k < cols; k += edgeK) {
        unpack_subblock32<Kind>(w_ptr0, k, column, w + r0 * edgeK);
        unpack_subblock32<Kind>(w_ptr1, k, column, w + r1 * edgeK);
        load_x_subblock8(input, half_in, in_base0 + k + column, x + r0 * edgeK + column);
        load_x_subblock8(input, half_in, in_base1 + k + column, x + r1 * edgeK + column);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(dest);
}

template <uint Kind>
inline void run_tensor_tile128(
    device const uchar *weights,
    device const void *input,
    device float *output,
    constant uint *p,
    uint2 tile,
    uint lane,
    threadgroup half *x,
    threadgroup half *w
) {
    constexpr uint edgeM = 64u, edgeN = 64u, edgeK = 32u;
    const uint cols = p[1], stride = p[5];
    const bool accumulate = (p[6] & 1u) != 0u, half_in = (p[6] & 2u) != 0u;
    const uint in_stride = p[7] ? p[7] : cols;
    tensor<threadgroup half, extents<int, edgeK, edgeM>, tensor_inline> a0(
        x, extents<int, edgeK, edgeM>());
    tensor<threadgroup half, extents<int, edgeK, edgeM>, tensor_inline> a1(
        x + edgeM * edgeK, extents<int, edgeK, edgeM>());
    tensor<threadgroup half, extents<int, edgeK, edgeN>, tensor_inline> b(
        w, extents<int, edgeK, edgeN>());
    constexpr auto desc = matmul2d_descriptor(edgeM, edgeN, edgeK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> multiply;
    auto acc0 = multiply.get_destination_cooperative_tensor<decltype(a0), decltype(b), float>();
    auto acc1 = multiply.get_destination_cooperative_tensor<decltype(a1), decltype(b), float>();
    uint base_tok = tile.y * 128u;
    tensor<device float, dextents<int, 2>, tensor_inline> result(
        output, dextents<int, 2>(stride, p[3]));
    auto dest0 = result.slice<edgeN, edgeM>(int(tile.x * edgeN), int(base_tok));
    auto dest1 = result.slice<edgeN, edgeM>(int(tile.x * edgeN), int(base_tok + edgeM));
    if (accumulate) {
        acc0.load(dest0);
        acc1.load(dest1);
    } else {
        for (ushort i = 0; i < acc0.get_capacity(); ++i) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    uint r0 = lane / 4u, r1 = r0 + 32u, column = (lane % 4u) * 8u;
    uint ch0 = tile.x * edgeN + r0, ch1 = ch0 + 32u;
    device const uchar *w_ptr0 = weights + ulong(ch0 + p[4]) * p[2];
    device const uchar *w_ptr1 = weights + ulong(ch1 + p[4]) * p[2];

    for (uint k = 0; k < cols; k += edgeK) {
        unpack_subblock32<Kind>(w_ptr0, k, column, w + r0 * edgeK);
        unpack_subblock32<Kind>(w_ptr1, k, column, w + r1 * edgeK);
        for (uint m = r0; m < 128u; m += 32u) {
            load_x_subblock8(input, half_in, ulong(base_tok + m) * in_stride + k + column,
                             x + m * edgeK + column);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a0, b, acc0);
        multiply.run(a1, b, acc1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc0.store(dest0);
    acc1.store(dest1);
}

#define DEFINE_TENSOR_KERNELS(SUFFIX, KIND)                                    \
kernel void q35_tensor_##SUFFIX(device const uchar *weights [[buffer(0)]],     \
                                device const void *input [[buffer(1)]],        \
                                device float *output [[buffer(2)]],            \
                                constant uint *p [[buffer(3)]],                \
                                uint2 tile [[threadgroup_position_in_grid]],   \
                                uint lane [[thread_index_in_threadgroup]]) {   \
    threadgroup half x[32 * 32], w[32 * 32];                                   \
    run_tensor_tile<KIND>(weights, input, output, p, tile, lane, x, w);        \
}                                                                              \
kernel void q35_tensor64_##SUFFIX(device const uchar *weights [[buffer(0)]],   \
                                  device const void *input [[buffer(1)]],      \
                                  device float *output [[buffer(2)]],          \
                                  constant uint *p [[buffer(3)]],              \
                                  uint2 tile [[threadgroup_position_in_grid]], \
                                  uint lane [[thread_index_in_threadgroup]]) { \
    threadgroup half x[64 * 32], w[64 * 32];                                   \
    run_tensor_tile64<KIND>(weights, input, output, p, tile, lane, x, w);      \
}                                                                              \
kernel void q35_tensor128_##SUFFIX(device const uchar *weights [[buffer(0)]],  \
                                   device const void *input [[buffer(1)]],     \
                                   device float *output [[buffer(2)]],         \
                                   constant uint *p [[buffer(3)]],             \
                                   uint2 tile [[threadgroup_position_in_grid]],\
                                   uint lane [[thread_index_in_threadgroup]]) {\
    threadgroup half x[128 * 32], w[64 * 32];                                  \
    run_tensor_tile128<KIND>(weights, input, output, p, tile, lane, x, w);     \
}

DEFINE_TENSOR_KERNELS(q4k, 4u)
DEFINE_TENSOR_KERNELS(q5k, 5u)
DEFINE_TENSOR_KERNELS(q6k, 6u)
DEFINE_TENSOR_KERNELS(q8_0, 8u)
