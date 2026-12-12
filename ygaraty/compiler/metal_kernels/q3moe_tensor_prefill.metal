#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Expert-grouped Metal 4 matmul2d tensor prefill kernels for Qwen3-MoE (Q4_K, Q5_K, Q6_K).
// Groups all prompt tokens in a tile (<= 512 tokens) by routed expert so each active expert's
// weight blocks are unpacked once and multiplied on hardware 16x32x32 tensor cores.

constant uint MAP_OFF_COUNT   = 256u;
constant uint MAP_OFF_SORTED  = 512u;
constant uint MAP_OFF_NACTIVE = 8704u;
constant uint MAP_OFF_ACTIVE  = 8705u;
constant uint MAP_OFF_HSCALE  = 9216u;
constant uint MAP_OFF_MIDMAX  = 10240u;

struct Q3MoeMapParams {
    uint tokens, topK, experts, hidden;
};

struct Q3MoeFguTensorParams {
    uint hidden, expertFfn, topK, tokens;
    uint gateRowBytes, gateExpBytes, upRowBytes, upExpBytes;
};

struct Q3MoeDownTensorParams {
    uint hidden, expertFfn, topK, tokens;
    uint downRowBytes, downExpBytes, pad0, pad1;
};

static inline void moe_kquant_sub_scale(device const uchar *block,
                                        uint sub,
                                        thread uint &scale,
                                        thread uint &minval) {
    uint3 sw = uint3(*reinterpret_cast<device const packed_uint3 *>(block + 4));
    uint sh = (sub & 3u) * 8u;
    uint lo_sc = (sw.x >> sh) & 63u;
    uint lo_mn = (sw.y >> sh) & 63u;
    uint hi_sc = ((sw.z >> sh) & 15u) | (((sw.x >> sh) >> 2u) & 48u);
    uint hi_mn = (((sw.z >> sh) >> 4u) & 15u) | (((sw.y >> sh) >> 2u) & 48u);
    scale = select(lo_sc, hi_sc, sub >= 4u);
    minval = select(lo_mn, hi_mn, sub >= 4u);
}

template <uint Kind>
inline void moe_unpack_subblock32(
    device const uchar *row_ptr,
    uint k,
    uint column,
    threadgroup half *w_row
) {
    if (Kind == 4u) {
        uint sub = (k >> 5u) & 7u;
        device const uchar *block = row_ptr + (k >> 8u) * 144u;
        uint scale, minval;
        moe_kquant_sub_scale(block, sub, scale, minval);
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
        uint scale, minval;
        moe_kquant_sub_scale(block, sub, scale, minval);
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
    } else {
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
    }
}

kernel void q3moe_build_expert_map(device const uint *top_ids [[buffer(0)]],
                                   device const float4 *h_in4 [[buffer(1)]],
                                   device uint *expert_map [[buffer(2)]],
                                   constant Q3MoeMapParams &p [[buffer(3)]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint sh_cnt[256];
    threadgroup uint sh_off[256];

    for (uint i = tid; i < 256u; i += 128u) {
        atomic_store_explicit(&sh_cnt[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_tok = min(p.tokens, 512u);
    uint total_pairs = min(n_tok * p.topK, 8192u);
    uint n_exp = min(p.experts, 256u);
    for (uint m = tid; m < total_pairs; m += 128u) {
        expert_map[MAP_OFF_MIDMAX + m] = 0u;
        uint e = top_ids[m];
        if (e < n_exp) {
            atomic_fetch_add_explicit(&sh_cnt[e], 1u, memory_order_relaxed);
        }
    }

    uint r16 = tid >> 3u, l8 = tid & 7u;
    uint hidden4 = p.hidden >> 2u;
    for (uint t_base = 0u; t_base < n_tok; t_base += 16u) {
        uint t = t_base + r16;
        float mx = 0.0f;
        if (t < n_tok) {
            device const float4 *hp = h_in4 + ulong(t) * hidden4;
            for (uint i = l8; i < hidden4; i += 8u) {
                float4 v = abs(hp[i]);
                mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, 4u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));
        mx = max(mx, simd_shuffle_xor(mx, 1u));
        if (l8 == 0u && t < n_tok) {
            float sc = (mx > 1024.0f) ? (mx * (1.0f / 1024.0f)) : 1.0f;
            expert_map[MAP_OFF_HSCALE + t] = as_type<uint>(sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint sum = 0u, na = 0u;
        for (uint e = 0u; e < n_exp; ++e) {
            uint c = atomic_load_explicit(&sh_cnt[e], memory_order_relaxed);
            sh_off[e] = sum;
            expert_map[e] = sum;
            expert_map[MAP_OFF_COUNT + e] = c;
            atomic_store_explicit(&sh_cnt[e], 0u, memory_order_relaxed);
            if (c > 0u) {
                expert_map[MAP_OFF_ACTIVE + na] = e;
                na++;
                sum += c;
            }
        }
        for (uint e = n_exp; e < 256u; ++e) {
            expert_map[e] = sum;
            expert_map[MAP_OFF_COUNT + e] = 0u;
        }
        expert_map[MAP_OFF_NACTIVE] = na;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = tid; m < total_pairs; m += 128u) {
        uint e = top_ids[m];
        if (e < n_exp) {
            uint pos = sh_off[e] + atomic_fetch_add_explicit(&sh_cnt[e], 1u, memory_order_relaxed);
            expert_map[MAP_OFF_SORTED + pos] = m;
        }
    }
}

template <uint Kind>
inline void run_moe_fgu_tensor(device const uchar *Wg,
                               device const uchar *Wu,
                               device const float *h_in,
                               device uint *expert_map,
                               device float *mid_out,
                               constant Q3MoeFguTensorParams &p,
                               uint2 tg,
                               uint tid,
                               threadgroup half *x_tile,
                               threadgroup half *wg_tile,
                               threadgroup half *wu_tile) {
    uint row_tile = tg.x, e = tg.y;
    uint nm = expert_map[MAP_OFF_COUNT + e];
    if (nm == 0u) return;
    uint row_base = row_tile * 32u;
    if (row_base >= p.expertFfn) return;
    uint start = expert_map[e];

    tensor<threadgroup half, extents<int, 32, 16>, tensor_inline> a(x_tile, extents<int, 32, 16>());
    tensor<threadgroup half, extents<int, 32, 32>, tensor_inline> bg(wg_tile, extents<int, 32, 32>());
    tensor<threadgroup half, extents<int, 32, 32>, tensor_inline> bu(wu_tile, extents<int, 32, 32>());
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;

    uint w_row = tid >> 2u;
    uint col8 = (tid & 3u) * 8u;
    device const uchar *gr_ptr = Wg + ulong(e) * p.gateExpBytes + ulong(row_base + w_row) * p.gateRowBytes;
    device const uchar *ur_ptr = Wu + ulong(e) * p.upExpBytes + ulong(row_base + w_row) * p.upRowBytes;

    for (uint base = 0u; base < nm; base += 16u) {
        uint ntok = min(16u, nm - base);
        auto acc_g = mm.get_destination_cooperative_tensor<decltype(a), decltype(bg), float>();
        auto acc_u = mm.get_destination_cooperative_tensor<decltype(a), decltype(bu), float>();
        for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }

        uint m_x = (w_row < ntok) ? expert_map[MAP_OFF_SORTED + start + base + w_row] : 0u;
        uint tok_x = m_x / p.topK;
        ulong h_base = ulong(tok_x) * p.hidden;
        float x_sc = (w_row < ntok) ? as_type<float>(expert_map[MAP_OFF_HSCALE + tok_x]) : 1.0f;
        float x_inv = 1.0f / x_sc;

        for (uint k = 0u; k < p.hidden; k += 32u) {
            moe_unpack_subblock32<Kind>(gr_ptr, k, col8, wg_tile + w_row * 32u);
            moe_unpack_subblock32<Kind>(ur_ptr, k, col8, wu_tile + w_row * 32u);
            if (w_row < 16u) {
                threadgroup half4 *xdst = reinterpret_cast<threadgroup half4 *>(x_tile + w_row * 32u + col8);
                if (w_row < ntok) {
                    device const float4 *fp = reinterpret_cast<device const float4 *>(h_in + h_base + k + col8);
                    xdst[0] = half4(fp[0] * x_inv);
                    xdst[1] = half4(fp[1] * x_inv);
                } else {
                    xdst[0] = half4(0.0h);
                    xdst[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(a, bg, acc_g);
            mm.run(a, bu, acc_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float *g_res = reinterpret_cast<threadgroup float *>(wg_tile);
        threadgroup float *u_res = reinterpret_cast<threadgroup float *>(wu_tile);
        tensor<threadgroup float, extents<int, 32, 16>, tensor_inline> dst_g(g_res, extents<int, 32, 16>());
        tensor<threadgroup float, extents<int, 32, 16>, tensor_inline> dst_u(u_res, extents<int, 32, 16>());
        acc_g.store(dst_g);
        acc_u.store(dst_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint total_out = ntok * 32u;
        for (uint idx = tid; idx < total_out; idx += 128u) {
            uint q = idx >> 5u, c = idx & 31u;
            uint m = expert_map[MAP_OFF_SORTED + start + base + q];
            float sc = as_type<float>(expert_map[MAP_OFF_HSCALE + (m / p.topK)]);
            float gv = g_res[idx] * sc, uv = u_res[idx] * sc;
            float val = (gv / (1.0f + exp(-gv))) * uv;
            mid_out[ulong(m) * p.expertFfn + row_base + c] = val;
            float tile_mx = simd_max(abs(val));
            if (c == 0u && tile_mx > 1024.0f) {
                atomic_fetch_max_explicit(
                    reinterpret_cast<device atomic_uint *>(expert_map + MAP_OFF_MIDMAX + m),
                    as_type<uint>(tile_mx),
                    memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint Kind>
inline void run_moe_down_tensor(device const uchar *Wd,
                                device const float *mid_in,
                                device const uint *expert_map,
                                device const float *top_weights,
                                device float *x_res,
                                constant Q3MoeDownTensorParams &p,
                                uint col_tile,
                                uint tid,
                                threadgroup half *x_tile,
                                threadgroup half *wd_tile) {
    uint col_base = col_tile * 32u;
    if (col_base >= p.hidden) return;
    uint n_rows = min(p.tokens, 512u);

    tensor<threadgroup half, extents<int, 32, 16>, tensor_inline> a(x_tile, extents<int, 32, 16>());
    tensor<threadgroup half, extents<int, 32, 32>, tensor_inline> bd(wd_tile, extents<int, 32, 32>());
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> mm;

    uint w_row = tid >> 2u;
    uint col8 = (tid & 3u) * 8u;
    uint n_active = expert_map[MAP_OFF_NACTIVE];

    for (uint ai = 0u; ai < n_active; ++ai) {
        uint e = expert_map[MAP_OFF_ACTIVE + ai];
        uint start = expert_map[e];
        uint nm = expert_map[MAP_OFF_COUNT + e];
        device const uchar *dr_ptr = Wd + ulong(e) * p.downExpBytes + ulong(col_base + w_row) * p.downRowBytes;

        for (uint base = 0u; base < nm; base += 16u) {
            uint ntok = min(16u, nm - base);
            auto acc_d = mm.get_destination_cooperative_tensor<decltype(a), decltype(bd), float>();
            for (ushort i = 0; i < acc_d.get_capacity(); ++i) {
                acc_d[i] = 0.0f;
            }

            uint m_x = (w_row < ntok) ? expert_map[MAP_OFF_SORTED + start + base + w_row] : 0u;
            ulong mid_base = ulong(m_x) * p.expertFfn;
            uint mx_bits = (w_row < ntok) ? expert_map[MAP_OFF_MIDMAX + m_x] : 0u;
            float x_inv = (mx_bits != 0u) ? (1024.0f / as_type<float>(mx_bits)) : 1.0f;

            for (uint k = 0u; k < p.expertFfn; k += 32u) {
                moe_unpack_subblock32<Kind>(dr_ptr, k, col8, wd_tile + w_row * 32u);
                if (w_row < 16u) {
                    threadgroup half4 *xdst = reinterpret_cast<threadgroup half4 *>(x_tile + w_row * 32u + col8);
                    if (w_row < ntok) {
                        device const float4 *fp = reinterpret_cast<device const float4 *>(mid_in + mid_base + k + col8);
                        xdst[0] = half4(fp[0] * x_inv);
                        xdst[1] = half4(fp[1] * x_inv);
                    } else {
                        xdst[0] = half4(0.0h);
                        xdst[1] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                mm.run(a, bd, acc_d);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float *d_res = reinterpret_cast<threadgroup float *>(wd_tile);
            tensor<threadgroup float, extents<int, 32, 16>, tensor_inline> dst_d(d_res, extents<int, 32, 16>());
            acc_d.store(dst_d);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint total_out = ntok * 32u;
            for (uint idx = tid; idx < total_out; idx += 128u) {
                uint q = idx >> 5u, c = idx & 31u;
                uint m = expert_map[MAP_OFF_SORTED + start + base + q];
                uint tr = m / p.topK;
                if (tr < n_rows) {
                    uint mb = expert_map[MAP_OFF_MIDMAX + m];
                    float sc = (mb != 0u) ? (as_type<float>(mb) * (1.0f / 1024.0f)) : 1.0f;
                    x_res[ulong(tr) * p.hidden + col_base + c] += (top_weights[m] * sc) * d_res[idx];
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

#define DEFINE_Q3MOE_TENSOR_KERNELS(SUFFIX, KIND) \
kernel void q3moe_fgu_tensor_##SUFFIX(device const uchar *Wg [[buffer(0)]], \
                                      device const uchar *Wu [[buffer(1)]], \
                                      device const float *h_in [[buffer(2)]], \
                                      device uint *expert_map [[buffer(3)]], \
                                      device float *mid_out [[buffer(4)]], \
                                      constant Q3MoeFguTensorParams &p [[buffer(5)]], \
                                      uint2 tg [[threadgroup_position_in_grid]], \
                                      uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half x_tile[16 * 32]; \
    threadgroup half wg_tile[32 * 32]; \
    threadgroup half wu_tile[32 * 32]; \
    run_moe_fgu_tensor<KIND>(Wg, Wu, h_in, expert_map, mid_out, p, tg, tid, x_tile, wg_tile, wu_tile); \
} \
kernel void q3moe_down_tensor_##SUFFIX(device const uchar *Wd [[buffer(0)]], \
                                       device const float *mid_in [[buffer(1)]], \
                                       device const uint *expert_map [[buffer(2)]], \
                                       device const float *top_weights [[buffer(3)]], \
                                       device float *x_res [[buffer(4)]], \
                                       constant Q3MoeDownTensorParams &p [[buffer(5)]], \
                                       uint tg_x [[threadgroup_position_in_grid]], \
                                       uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half x_tile[16 * 32]; \
    threadgroup half wd_tile[32 * 32]; \
    run_moe_down_tensor<KIND>(Wd, mid_in, expert_map, top_weights, x_res, p, tg_x, tid, x_tile, wd_tile); \
}

DEFINE_Q3MOE_TENSOR_KERNELS(q4k, 4u)
DEFINE_Q3MOE_TENSOR_KERNELS(q5k, 5u)
DEFINE_Q3MOE_TENSOR_KERNELS(q6k, 6u)
