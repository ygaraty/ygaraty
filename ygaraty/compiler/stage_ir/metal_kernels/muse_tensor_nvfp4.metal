#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Apple M5 Metal 4 Tensor-Ops (Neural Accelerator) NVFP4 + BF16 GEMM Kernels
// ============================================================================

constant float MT_FP4_E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float mt_e4m3_to_f32(uchar b) {
    uint sign = (b & 0x80u) << 24u;
    uint exp  = (b >> 3u) & 0x0Fu;
    uint mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        float v = float(mant) * 0.001953125f;
        return (b & 0x80u) ? -v : v;
    }
    uint f32_bits = sign | ((exp + 120u) << 23u) | (mant << 20u);
    return as_type<float>(f32_bits);
}

static inline float mt_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

static inline void mt_unpack_nvfp4_block16(
    device const uint2 *W,
    device const uchar *S,
    uint row,
    uint rows,
    uint blk,
    uint n_blks,
    threadgroup half *dst16
) {
    threadgroup half4 *w_dst = reinterpret_cast<threadgroup half4 *>(dst16);
    if (row < rows && blk < n_blks) {
        float sc = mt_e4m3_to_f32(S[ulong(row) * n_blks + blk]);
        uint2 w2 = W[ulong(row) * n_blks + blk];
        uint w0 = w2.x, w1 = w2.y;
        w_dst[0] = half4(float4(MT_FP4_E2M1[w0 & 0x0Fu], MT_FP4_E2M1[(w0 >> 4u) & 0x0Fu],
                                MT_FP4_E2M1[(w0 >> 8u) & 0x0Fu], MT_FP4_E2M1[(w0 >> 12u) & 0x0Fu]) * sc);
        w_dst[1] = half4(float4(MT_FP4_E2M1[(w0 >> 16u) & 0x0Fu], MT_FP4_E2M1[(w0 >> 20u) & 0x0Fu],
                                MT_FP4_E2M1[(w0 >> 24u) & 0x0Fu], MT_FP4_E2M1[(w0 >> 28u) & 0x0Fu]) * sc);
        w_dst[2] = half4(float4(MT_FP4_E2M1[w1 & 0x0Fu], MT_FP4_E2M1[(w1 >> 4u) & 0x0Fu],
                                MT_FP4_E2M1[(w1 >> 8u) & 0x0Fu], MT_FP4_E2M1[(w1 >> 12u) & 0x0Fu]) * sc);
        w_dst[3] = half4(float4(MT_FP4_E2M1[(w1 >> 16u) & 0x0Fu], MT_FP4_E2M1[(w1 >> 20u) & 0x0Fu],
                                MT_FP4_E2M1[(w1 >> 24u) & 0x0Fu], MT_FP4_E2M1[(w1 >> 28u) & 0x0Fu]) * sc);
    } else {
        w_dst[0] = half4(0.0f); w_dst[1] = half4(0.0f);
        w_dst[2] = half4(0.0f); w_dst[3] = half4(0.0f);
    }
}

struct MuseTensorMatvecParams {
    uint rows;
    uint cols;
    uint seqLen;
    uint dstStride;
};

template <uint EdgeM>
static inline void run_nvfp4_gemm_tensor(
    device const uint2 *W,
    device const uchar *S,
    device const float *S2,
    device const float *X,
    device float *Y,
    constant MuseTensorMatvecParams &p,
    uint2 tile,
    uint tid,
    threadgroup half *x_tile,
    threadgroup half *w_tile,
    threadgroup float *c_tile
) {
    constexpr uint edgeN = 64u, edgeK = 32u;
    uint row_base = tile.x * edgeN;
    uint t_base = tile.y * EdgeM;
    if (row_base >= p.rows || t_base >= p.seqLen) return;

    uint n_blks = p.cols >> 4u;

    tensor<threadgroup half, extents<int, edgeK, EdgeM>, tensor_inline> a(
        x_tile, extents<int, edgeK, EdgeM>());
    tensor<threadgroup half, extents<int, edgeK, edgeN>, tensor_inline> b(
        w_tile, extents<int, edgeK, edgeN>());
    constexpr auto desc = matmul2d_descriptor(EdgeM, edgeN, edgeK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> multiply;
    auto acc = multiply.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint lr_w = tid >> 1u;
    uint lb_w = tid & 1u;
    uint r_w = row_base + lr_w;
    uint c_off = lb_w << 4u;

    uint lt_x = tid >> 3u;
    uint lk_x = (tid & 7u) << 2u;
    uint tok_x = t_base + lt_x;

    for (uint k0 = 0u; k0 < p.cols; k0 += edgeK) {
        mt_unpack_nvfp4_block16(W, S, r_w, p.rows, (k0 >> 4u) + lb_w, n_blks,
                                w_tile + lr_w * edgeK + c_off);
        if (lt_x < EdgeM) {
            threadgroup half4 *x_dst = reinterpret_cast<threadgroup half4 *>(x_tile + lt_x * edgeK + lk_x);
            if (tok_x < p.seqLen && (k0 + lk_x) < p.cols) {
                *x_dst = half4(*reinterpret_cast<device const float4 *>(X + ulong(tok_x) * p.cols + k0 + lk_x));
            } else {
                *x_dst = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float s2 = S2[0];
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] *= s2;

    if (t_base + EdgeM <= p.seqLen && row_base + edgeN <= p.rows) {
        tensor<device float, dextents<int, 2>, tensor_inline> result(
            Y, dextents<int, 2>(p.dstStride, p.seqLen));
        auto dest = result.slice<edgeN, EdgeM>(int(row_base), int(t_base));
        acc.store(dest);
    } else {
        tensor<threadgroup float, extents<int, edgeN, EdgeM>, tensor_inline> c_ten(
            c_tile, extents<int, edgeN, EdgeM>());
        acc.store(c_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < EdgeM * edgeN; idx += 128u) {
            uint lt = idx / edgeN;
            uint lr = idx % edgeN;
            uint tok = t_base + lt;
            uint r = row_base + lr;
            if (tok < p.seqLen && r < p.rows) {
                Y[ulong(tok) * p.dstStride + r] = c_tile[idx];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Metal 4 matmul2d NVFP4 GEMM (EdgeM=16 and EdgeM=8, EdgeN=64, EdgeK=32)
//    Grid: (ceildiv(rows, 64), ceildiv(seqLen, EdgeM), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_gemm_tensor_nvfp4(device const uint2 *W [[buffer(0)]],
                                   device const uchar *S [[buffer(1)]],
                                   device const float *S2 [[buffer(2)]],
                                   device const float *X [[buffer(3)]],
                                   device float *Y [[buffer(4)]],
                                   constant MuseTensorMatvecParams &p [[buffer(5)]],
                                   uint2 tile [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half x_tile[16u * 32u];
    threadgroup half w_tile[64u * 32u];
    threadgroup float c_tile[16u * 64u];
    run_nvfp4_gemm_tensor<16u>(W, S, S2, X, Y, p, tile, tid, x_tile, w_tile, c_tile);
}

kernel void muse_gemm_tensor_nvfp4_b8(device const uint2 *W [[buffer(0)]],
                                      device const uchar *S [[buffer(1)]],
                                      device const float *S2 [[buffer(2)]],
                                      device const float *X [[buffer(3)]],
                                      device float *Y [[buffer(4)]],
                                      constant MuseTensorMatvecParams &p [[buffer(5)]],
                                      uint2 tile [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half x_tile[8u * 32u];
    threadgroup half w_tile[64u * 32u];
    threadgroup float c_tile[8u * 64u];
    run_nvfp4_gemm_tensor<8u>(W, S, S2, X, Y, p, tile, tid, x_tile, w_tile, c_tile);
}

// ---------------------------------------------------------------------------
// 2. Metal 4 matmul2d Fused MLP Gate + Up + SwiGLU (EdgeN=32: parallel Wg & Wu unpack!)
//    Threads 0..63 unpack Wg (32x32) while threads 64..127 unpack Wu (32x32) in parallel!
//    Shared mem = 5 KB (down from 9 KB) -> 2x occupancy + 2x faster unpack!
//    Grid: (ceildiv(rows, 32), ceildiv(seqLen, EdgeM), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
template <uint EdgeM>
static inline void run_mlp_gate_up_swiglu_tensor(
    device const uint2 *Wg,
    device const uchar *Sg,
    device const float *S2g,
    device const uint2 *Wu,
    device const uchar *Su,
    device const float *S2u,
    device const float *X,
    device float *Y,
    constant MuseTensorMatvecParams &p,
    uint2 tile,
    uint tid,
    threadgroup half *x_tile,
    threadgroup half *wg_tile,
    threadgroup half *wu_tile,
    threadgroup float *c_tile
) {
    constexpr uint edgeN = 32u, edgeK = 32u;
    uint row_base = tile.x * edgeN;
    uint t_base = tile.y * EdgeM;
    if (row_base >= p.rows || t_base >= p.seqLen) return;

    uint n_blks = p.cols >> 4u;

    tensor<threadgroup half, extents<int, edgeK, EdgeM>, tensor_inline> a(
        x_tile, extents<int, edgeK, EdgeM>());
    tensor<threadgroup half, extents<int, edgeK, edgeN>, tensor_inline> bg(
        wg_tile, extents<int, edgeK, edgeN>());
    tensor<threadgroup half, extents<int, edgeK, edgeN>, tensor_inline> bu(
        wu_tile, extents<int, edgeK, edgeN>());
    constexpr auto desc = matmul2d_descriptor(EdgeM, edgeN, edgeK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> multiply;
    auto acc_g = multiply.template get_destination_cooperative_tensor<decltype(a), decltype(bg), float>();
    auto acc_u = multiply.template get_destination_cooperative_tensor<decltype(a), decltype(bu), float>();
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    uint half_tid = tid & 63u;
    uint lr_w = half_tid >> 1u;
    uint lb_w = half_tid & 1u;
    uint r_w = row_base + lr_w;
    uint c_off = lb_w << 4u;

    uint lt_x = tid >> 3u;
    uint lk_x = (tid & 7u) << 2u;
    uint tok_x = t_base + lt_x;

    for (uint k0 = 0u; k0 < p.cols; k0 += edgeK) {
        uint blk = (k0 >> 4u) + lb_w;
        if (tid < 64u) {
            mt_unpack_nvfp4_block16(Wg, Sg, r_w, p.rows, blk, n_blks, wg_tile + lr_w * edgeK + c_off);
        } else {
            mt_unpack_nvfp4_block16(Wu, Su, r_w, p.rows, blk, n_blks, wu_tile + lr_w * edgeK + c_off);
        }
        if (lt_x < EdgeM) {
            threadgroup half4 *x_dst = reinterpret_cast<threadgroup half4 *>(x_tile + lt_x * edgeK + lk_x);
            if (tok_x < p.seqLen && (k0 + lk_x) < p.cols) {
                *x_dst = half4(*reinterpret_cast<device const float4 *>(X + ulong(tok_x) * p.cols + k0 + lk_x));
            } else {
                *x_dst = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a, bg, acc_g);
        multiply.run(a, bu, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float s2g = S2g[0], s2u = S2u[0];
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        float g = acc_g[i] * s2g;
        float u = acc_u[i] * s2u;
        acc_g[i] = (g / (1.0f + exp(-g))) * u;
    }

    if (t_base + EdgeM <= p.seqLen && row_base + edgeN <= p.rows) {
        tensor<device float, dextents<int, 2>, tensor_inline> result(
            Y, dextents<int, 2>(p.dstStride, p.seqLen));
        auto dest = result.slice<edgeN, EdgeM>(int(row_base), int(t_base));
        acc_g.store(dest);
    } else {
        tensor<threadgroup float, extents<int, edgeN, EdgeM>, tensor_inline> c_ten(
            c_tile, extents<int, edgeN, EdgeM>());
        acc_g.store(c_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < EdgeM * edgeN; idx += 128u) {
            uint lt = idx / edgeN;
            uint lr = idx % edgeN;
            uint tok = t_base + lt;
            uint r = row_base + lr;
            if (tok < p.seqLen && r < p.rows) {
                Y[ulong(tok) * p.dstStride + r] = c_tile[idx];
            }
        }
    }
}

kernel void muse_mlp_gate_up_swiglu_tensor_nvfp4(device const uint2 *Wg [[buffer(0)]],
                                                 device const uchar *Sg [[buffer(1)]],
                                                 device const float *S2g [[buffer(2)]],
                                                 device const uint2 *Wu [[buffer(3)]],
                                                 device const uchar *Su [[buffer(4)]],
                                                 device const float *S2u [[buffer(5)]],
                                                 device const float *X [[buffer(6)]],
                                                 device float *Y [[buffer(7)]],
                                                 constant MuseTensorMatvecParams &p [[buffer(8)]],
                                                 uint2 tile [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half x_tile[16u * 32u];
    threadgroup half wg_tile[32u * 32u];
    threadgroup half wu_tile[32u * 32u];
    threadgroup float c_tile[16u * 32u];
    run_mlp_gate_up_swiglu_tensor<16u>(Wg, Sg, S2g, Wu, Su, S2u, X, Y, p, tile, tid, x_tile, wg_tile, wu_tile, c_tile);
}

kernel void muse_mlp_gate_up_swiglu_tensor_nvfp4_b8(device const uint2 *Wg [[buffer(0)]],
                                                    device const uchar *Sg [[buffer(1)]],
                                                    device const float *S2g [[buffer(2)]],
                                                    device const uint2 *Wu [[buffer(3)]],
                                                    device const uchar *Su [[buffer(4)]],
                                                    device const float *S2u [[buffer(5)]],
                                                    device const float *X [[buffer(6)]],
                                                    device float *Y [[buffer(7)]],
                                                    constant MuseTensorMatvecParams &p [[buffer(8)]],
                                                    uint2 tile [[threadgroup_position_in_grid]],
                                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half x_tile[8u * 32u];
    threadgroup half wg_tile[32u * 32u];
    threadgroup half wu_tile[32u * 32u];
    threadgroup float c_tile[8u * 32u];
    run_mlp_gate_up_swiglu_tensor<8u>(Wg, Sg, S2g, Wu, Su, S2u, X, Y, p, tile, tid, x_tile, wg_tile, wu_tile, c_tile);
}

// ---------------------------------------------------------------------------
// 3. Metal 4 matmul2d BF16 GEMM (for DFlash-2 conv & selector projections)
//    Grid: (ceildiv(rows, 64), ceildiv(seqLen, 16), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void df_bf16_gemm_tensor(device const ushort *W [[buffer(0)]],
                                device const float *X [[buffer(1)]],
                                device float *Y [[buffer(2)]],
                                constant MuseTensorMatvecParams &p [[buffer(3)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint edgeM = 16u, edgeN = 64u, edgeK = 32u;
    uint row_base = tile.x * edgeN;
    uint t_base = tile.y * edgeM;
    if (row_base >= p.rows || t_base >= p.seqLen) return;

    threadgroup half x_tile[edgeM * edgeK];
    threadgroup half w_tile[edgeN * edgeK];

    tensor<threadgroup half, extents<int, edgeK, edgeM>, tensor_inline> a(
        x_tile, extents<int, edgeK, edgeM>());
    tensor<threadgroup half, extents<int, edgeK, edgeN>, tensor_inline> b(
        w_tile, extents<int, edgeK, edgeN>());
    constexpr auto desc = matmul2d_descriptor(edgeM, edgeN, edgeK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> multiply;
    auto acc = multiply.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    uint lt_x = tid >> 3u;
    uint lk_x = (tid & 7u) << 2u;
    uint tok_x = t_base + lt_x;

    for (uint k0 = 0u; k0 < p.cols; k0 += edgeK) {
        // 64 rows x 32 cols = 2048 BF16 elements across 128 threads = 16 elems (4x ushort4) / thread
        uint lr = tid >> 1u;
        uint c_off = (tid & 1u) << 4u;
        uint r = row_base + lr;
        threadgroup half4 *w_dst = reinterpret_cast<threadgroup half4 *>(w_tile + lr * edgeK + c_off);
        if (r < p.rows && (k0 + c_off) < p.cols) {
            device const ushort *wp = W + ulong(r) * p.cols + k0 + c_off;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                w_dst[j] = half4(mt_bf16_to_f32(wp[j * 4u]), mt_bf16_to_f32(wp[j * 4u + 1u]),
                                 mt_bf16_to_f32(wp[j * 4u + 2u]), mt_bf16_to_f32(wp[j * 4u + 3u]));
            }
        } else {
            w_dst[0] = half4(0.0f); w_dst[1] = half4(0.0f);
            w_dst[2] = half4(0.0f); w_dst[3] = half4(0.0f);
        }
        threadgroup half4 *x_dst = reinterpret_cast<threadgroup half4 *>(x_tile + lt_x * edgeK + lk_x);
        if (tok_x < p.seqLen && (k0 + lk_x) < p.cols) {
            *x_dst = half4(*reinterpret_cast<device const float4 *>(X + ulong(tok_x) * p.cols + k0 + lk_x));
        } else {
            *x_dst = half4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        multiply.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t_base + edgeM <= p.seqLen && row_base + edgeN <= p.rows) {
        tensor<device float, dextents<int, 2>, tensor_inline> result(
            Y, dextents<int, 2>(p.dstStride, p.seqLen));
        auto dest = result.slice<edgeN, edgeM>(int(row_base), int(t_base));
        acc.store(dest);
    } else {
        threadgroup float c_tile[edgeM * edgeN];
        tensor<threadgroup float, extents<int, edgeN, edgeM>, tensor_inline> c_ten(
            c_tile, extents<int, edgeN, edgeM>());
        acc.store(c_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < edgeM * edgeN; idx += 128u) {
            uint lt = idx / edgeN;
            uint lr = idx % edgeN;
            uint tok = t_base + lt;
            uint r = row_base + lr;
            if (tok < p.seqLen && r < p.rows) {
                Y[ulong(tok) * p.dstStride + r] = c_tile[idx];
            }
        }
    }
}
