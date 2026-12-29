#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct ViewDesc {
    uint rows;
    uint cols;
    uint offset;
    uint stride;
};

struct PointDims {
    uint m;
    uint n;
    uint k;
    uint op;
    ViewDesc a;
    ViewDesc b;
    ViewDesc c;
    ViewDesc dest;
    float p0;   // lr / factor / clip_norm / label_smoothing / eps
    float p1;   // beta1
    float p2;   // beta2
    float p3;   // epsilon
    float p4;   // 1 - beta1^step
    float p5;   // 1 - beta2^step
    uint count;
    uint ignore_index;
    uint targets_offset;
    uint aux_index; // layer_norm_backward index (0, 1, 2)
};

struct ConvDims {
    uint n;
    uint ci;
    uint h;
    uint w;
    uint co;
    uint k;
    uint op;
    uint total;
    uint a_offset;
    uint b_offset;
    uint bias_offset;
    uint out_offset;
};

inline uint at_view(ViewDesc v, uint r, uint col) {
    uint rr = (v.rows == 1u) ? 0u : r;
    uint cc = (v.cols == 1u) ? 0u : col;
    return v.offset + rr * v.stride + cc;
}

inline void store_checked(device float *arena, ViewDesc dest, uint r, uint col, float val, device atomic_uint *fault) {
    if (!isfinite(val)) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
    arena[dest.offset + r * dest.stride + col] = val;
}

// Hardware-accelerated 32x32x32 tiled GEMM using Apple Silicon simdgroup_matrix (FP32)
// Threadgroup: 128 threads = 4 simdgroups (2x2 layout of 16x16 per simdgroup, zero register spill)
kernel void matmul_simd_f32(
    device float *arena [[buffer(0)]],
    constant PointDims &d [[buffer(1)]],
    device atomic_uint *fault [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    threadgroup float As[BM][BK];
    threadgroup float Bs[BK][BN];

    uint block_row = tgpig.y * BM;
    uint block_col = tgpig.x * BN;

    uint sg_row = (sgid / 2u) * 16u;
    uint sg_col = (sgid % 2u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < d.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gr = block_row + r;
            uint gc = k0 + c;
            As[r][c] = (gr < d.m && gc < d.k) ? arena[at_view(d.a, gr, gc)] : 0.0f;
        }
        for (uint idx = tid; idx < BK * BN; idx += 128u) {
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gr = k0 + r;
            uint gc = block_col + c;
            Bs[r][c] = (gr < d.k && gc < d.n) ? arena[at_view(d.b, gr, gc)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_float8x8 a_frag[2];
            simdgroup_float8x8 b_frag[2];
            simdgroup_load(a_frag[0], &As[sg_row + 0][kk], BK);
            simdgroup_load(a_frag[1], &As[sg_row + 8][kk], BK);
            simdgroup_load(b_frag[0], &Bs[kk][sg_col + 0], BN);
            simdgroup_load(b_frag[1], &Bs[kk][sg_col + 8], BN);
            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM][BN];
    simdgroup_store(acc[0][0], &Cs[sg_row + 0][sg_col + 0], BN);
    simdgroup_store(acc[0][1], &Cs[sg_row + 0][sg_col + 8], BN);
    simdgroup_store(acc[1][0], &Cs[sg_row + 8][sg_col + 0], BN);
    simdgroup_store(acc[1][1], &Cs[sg_row + 8][sg_col + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint gr = block_row + r;
        uint gc = block_col + c;
        if (gr < d.m && gc < d.n) {
            store_checked(arena, d.dest, gr, gc, Cs[r][c], fault);
        }
    }
}

// Mixed-precision FP16-compute / FP32-accumulate 32x32x32 GEMM
kernel void matmul_simd_f16_accum_f32(
    device float *arena [[buffer(0)]],
    constant PointDims &d [[buffer(1)]],
    device atomic_uint *fault [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    threadgroup half As[BM][BK];
    threadgroup half Bs[BK][BN];

    uint block_row = tgpig.y * BM;
    uint block_col = tgpig.x * BN;

    uint sg_row = (sgid / 2u) * 16u;
    uint sg_col = (sgid % 2u) * 16u;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < d.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gr = block_row + r;
            uint gc = k0 + c;
            As[r][c] = (gr < d.m && gc < d.k) ? half(arena[at_view(d.a, gr, gc)]) : half(0.0h);
        }
        for (uint idx = tid; idx < BK * BN; idx += 128u) {
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gr = k0 + r;
            uint gc = block_col + c;
            Bs[r][c] = (gr < d.k && gc < d.n) ? half(arena[at_view(d.b, gr, gc)]) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            simdgroup_load(a_frag[0], &As[sg_row + 0][kk], BK);
            simdgroup_load(a_frag[1], &As[sg_row + 8][kk], BK);
            simdgroup_load(b_frag[0], &Bs[kk][sg_col + 0], BN);
            simdgroup_load(b_frag[1], &Bs[kk][sg_col + 8], BN);
            simdgroup_multiply_accumulate(acc[0][0], a_frag[0], b_frag[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a_frag[0], b_frag[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a_frag[1], b_frag[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a_frag[1], b_frag[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM][BN];
    simdgroup_store(acc[0][0], &Cs[sg_row + 0][sg_col + 0], BN);
    simdgroup_store(acc[0][1], &Cs[sg_row + 0][sg_col + 8], BN);
    simdgroup_store(acc[1][0], &Cs[sg_row + 8][sg_col + 0], BN);
    simdgroup_store(acc[1][1], &Cs[sg_row + 8][sg_col + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx >> 5u;
        uint c = idx & 31u;
        uint gr = block_row + r;
        uint gc = block_col + c;
        if (gr < d.m && gc < d.n) {
            store_checked(arena, d.dest, gr, gc, Cs[r][c], fault);
        }
    }
}

// Fast vectorized FP32 -> FP16 conversion for MPS mixed-precision GEMM
kernel void cast_f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant uint3 &cfg [[buffer(2)]], // x=src_offset, y=dst_offset, z=count
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= cfg.z) return;
    dst[cfg.y + gid] = half(src[cfg.x + gid]);
}

// Pointwise, reduction, loss, norm, softmax, and optimizer kernels (FP32)
// Op codes match RESIDENT_OPS + Transformer extensions:
// 0: copy, 1: add, 2: mul, 3: scale, 4: relu, 5: relu_backward,
// 6: transpose, 7: sum, 8: sum_squares, 9: reduce_rows, 10: inverse_norm,
// 11: adam_m, 12: adam_v, 13: adam_update, 14: cross_entropy, 15: ce_backward,
// 16: clip_gradient, 17: sgd, 18: softmax, 19: softmax_backward,
// 20: layer_norm, 21: layer_norm_backward, 22: embedding, 23: embedding_backward,
// 24: causal_mask, 25: mha_causal_fwd (a=QKV[BT,3D] -> dest=O[BT,D]),
// 26: mha_causal_bwd (a=QKV[BT,3D], b=dO[BT,D] -> dest=dQKV[BT,3D])
kernel void point_f32(
    device float *arena [[buffer(0)]],
    constant PointDims &d [[buffer(1)]],
    device atomic_uint *fault [[buffer(2)]],
    device const uint *targets [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = d.m * d.n;
    if (gid >= total) return;
    uint row = gid / d.n;
    uint col = gid % d.n;
    float value = 0.0f;
    uint op = d.op;

    if (op == 6u) {
        value = arena[at_view(d.a, col, row)];
    } else if (op == 7u || op == 8u) {
        for (uint r = 0; r < d.a.rows; r++) {
            for (uint j = 0; j < d.a.cols; j++) {
                float x = arena[at_view(d.a, r, j)];
                value += (op == 8u) ? (x * x) : x;
            }
        }
    } else if (op == 9u) {
        for (uint r = 0; r < d.a.rows; r++) {
            value += arena[at_view(d.a, r, col)];
        }
    } else if (op == 14u || op == 15u) {
        uint first = (op == 15u) ? row : 0u;
        uint last = (op == 15u) ? (row + 1u) : d.a.rows;
        for (uint r = first; r < last; r++) {
            uint t = targets[d.targets_offset + r];
            if (t == d.ignore_index) continue;
            float highest = arena[at_view(d.a, r, 0u)];
            for (uint j = 1u; j < d.a.cols; j++) {
                float x = arena[at_view(d.a, r, j)];
                if (x > highest) highest = x;
            }
            float sum_exp = 0.0f;
            float sum_x = 0.0f;
            for (uint j = 0u; j < d.a.cols; j++) {
                float x = arena[at_view(d.a, r, j)] - highest;
                sum_exp += exp(x);
                sum_x += x;
            }
            if (op == 14u) {
                float logtotal = log(sum_exp);
                float target_loss = logtotal - (arena[at_view(d.a, r, t)] - highest);
                float smooth_loss = logtotal - sum_x / float(d.a.cols);
                value += (1.0f - d.p0) * target_loss + d.p0 * smooth_loss;
            } else {
                float prob = exp(arena[at_view(d.a, r, col)] - highest) / sum_exp;
                float g = prob - d.p0 / float(d.a.cols);
                if (col == t) g -= (1.0f - d.p0);
                value = g * arena[at_view(d.b, 0u, 0u)];
            }
        }
        value /= float(d.count);
    } else if (op == 18u) {
        // softmax over row
        float highest = -INFINITY;
        for (uint j = 0; j < d.a.cols; j++) {
            float x = arena[at_view(d.a, row, j)];
            if (x > highest) highest = x;
        }
        float sum_exp = 0.0f;
        for (uint j = 0; j < d.a.cols; j++) {
            sum_exp += exp(arena[at_view(d.a, row, j)] - highest);
        }
        value = exp(arena[at_view(d.a, row, col)] - highest) / sum_exp;
    } else if (op == 19u) {
        // softmax_backward: a * (b - sum_j(a_j * b_j))
        float dot = 0.0f;
        for (uint j = 0; j < d.a.cols; j++) {
            dot += arena[at_view(d.a, row, j)] * arena[at_view(d.b, row, j)];
        }
        value = arena[at_view(d.a, row, col)] * (arena[at_view(d.b, row, col)] - dot);
    } else if (op == 20u) {
        // layer_norm: a=x, b=gamma, c=beta, p3=eps
        float mean = 0.0f;
        for (uint j = 0; j < d.a.cols; j++) mean += arena[at_view(d.a, row, j)];
        mean /= float(d.a.cols);
        float var = 0.0f;
        for (uint j = 0; j < d.a.cols; j++) {
            float diff = arena[at_view(d.a, row, j)] - mean;
            var += diff * diff;
        }
        var /= float(d.a.cols);
        float inv = rsqrt(var + d.p3);
        float norm = (arena[at_view(d.a, row, col)] - mean) * inv;
        value = norm * arena[at_view(d.b, 0u, col)] + arena[at_view(d.c, 0u, col)];
    } else if (op == 21u) {
        // layer_norm_backward: a=x, b=gamma, c=dout, aux_index=0(dx),1(dgamma),2(dbeta)
        if (d.aux_index == 2u) {
            for (uint r = 0; r < d.c.rows; r++) value += arena[at_view(d.c, r, col)];
        } else if (d.aux_index == 1u) {
            for (uint r = 0; r < d.a.rows; r++) {
                float mean = 0.0f;
                for (uint j = 0; j < d.a.cols; j++) mean += arena[at_view(d.a, r, j)];
                mean /= float(d.a.cols);
                float var = 0.0f;
                for (uint j = 0; j < d.a.cols; j++) {
                    float diff = arena[at_view(d.a, r, j)] - mean;
                    var += diff * diff;
                }
                float inv = rsqrt(var / float(d.a.cols) + d.p3);
                float norm = (arena[at_view(d.a, r, col)] - mean) * inv;
                value += arena[at_view(d.c, r, col)] * norm;
            }
        } else {
            float mean = 0.0f;
            for (uint j = 0; j < d.a.cols; j++) mean += arena[at_view(d.a, row, j)];
            mean /= float(d.a.cols);
            float var = 0.0f;
            for (uint j = 0; j < d.a.cols; j++) {
                float diff = arena[at_view(d.a, row, j)] - mean;
                var += diff * diff;
            }
            float inv = rsqrt(var / float(d.a.cols) + d.p3);
            float g_mean = 0.0f;
            float g_norm_mean = 0.0f;
            for (uint j = 0; j < d.a.cols; j++) {
                float norm_j = (arena[at_view(d.a, row, j)] - mean) * inv;
                float g_j = arena[at_view(d.c, row, j)] * arena[at_view(d.b, 0u, j)];
                g_mean += g_j;
                g_norm_mean += g_j * norm_j;
            }
            g_mean /= float(d.a.cols);
            g_norm_mean /= float(d.a.cols);
            float norm_c = (arena[at_view(d.a, row, col)] - mean) * inv;
            float g_c = arena[at_view(d.c, row, col)] * arena[at_view(d.b, 0u, col)];
            value = inv * (g_c - g_mean - norm_c * g_norm_mean);
        }
    } else if (op == 22u) {
        // embedding: a=weight (vocab, dim), targets[targets_offset + row] = token id
        uint tok = targets[d.targets_offset + row];
        value = arena[at_view(d.a, tok, col)];
    } else if (op == 23u) {
        // embedding_backward: a=dout (N, dim), dest=(vocab, dim); row=vocab_id, col=dim
        for (uint r = 0; r < d.a.rows; r++) {
            if (targets[d.targets_offset + r] == row) {
                value += arena[at_view(d.a, r, col)];
            }
        }
    } else if (op == 24u) {
        // causal_mask: a=scores (B*H*T, T), mask where col > (row % T) -> -1e9
        uint seq_len = d.a.cols;
        uint q_pos = row % seq_len;
        value = (col > q_pos) ? -1e9f : arena[at_view(d.a, row, col)];
    } else if (op == 25u) {
        // Fused batched multi-head causal attention forward (zero score VRAM):
        // a = QKV (B*T, 3*D), dest = O (B*T, D), count = T, aux_index = Dh, p0 = 1/sqrt(Dh)
        uint T = d.count;
        uint Dh = d.aux_index;
        uint D = d.n;
        uint b_base = (row / T) * T;
        uint q_pos = row % T;
        uint h_off = (col / Dh) * Dh;
        float max_s = -INFINITY;
        for (uint k_pos = 0u; k_pos <= q_pos; k_pos++) {
            float dot = 0.0f;
            uint k_row = b_base + k_pos;
            for (uint j = 0u; j < Dh; j++) {
                dot += arena[at_view(d.a, row, h_off + j)] * arena[at_view(d.a, k_row, D + h_off + j)];
            }
            dot *= d.p0;
            if (dot > max_s) max_s = dot;
        }
        float sum_e = 0.0f;
        float acc = 0.0f;
        for (uint k_pos = 0u; k_pos <= q_pos; k_pos++) {
            float dot = 0.0f;
            uint k_row = b_base + k_pos;
            for (uint j = 0u; j < Dh; j++) {
                dot += arena[at_view(d.a, row, h_off + j)] * arena[at_view(d.a, k_row, D + h_off + j)];
            }
            float w = exp(dot * d.p0 - max_s);
            sum_e += w;
            acc += w * arena[at_view(d.a, k_row, 2u * D + col)];
        }
        value = acc / sum_e;
    } else if (op == 26u) {
        // Fused batched multi-head causal attention backward (zero score VRAM):
        // a = QKV (B*T, 3*D), b = dO (B*T, D), dest = dQKV (B*T, 3*D), count = T, aux_index = Dh, p0 = 1/sqrt(Dh)
        uint T = d.count;
        uint Dh = d.aux_index;
        uint D = d.b.cols;
        uint part = col / D; // 0=dQ, 1=dK, 2=dV
        uint c = col % D;
        uint b_base = (row / T) * T;
        uint pos = row % T;
        uint h_off = (c / Dh) * Dh;
        if (part == 0u) {
            // dQ[b, pos, c]
            float max_s = -INFINITY;
            for (uint k_pos = 0u; k_pos <= pos; k_pos++) {
                float dot = 0.0f;
                uint k_row = b_base + k_pos;
                for (uint j = 0u; j < Dh; j++)
                    dot += arena[at_view(d.a, row, h_off + j)] * arena[at_view(d.a, k_row, D + h_off + j)];
                dot *= d.p0;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            float sum_ep = 0.0f;
            for (uint k_pos = 0u; k_pos <= pos; k_pos++) {
                float dot = 0.0f;
                float dp = 0.0f;
                uint k_row = b_base + k_pos;
                for (uint j = 0u; j < Dh; j++) {
                    dot += arena[at_view(d.a, row, h_off + j)] * arena[at_view(d.a, k_row, D + h_off + j)];
                    dp += arena[at_view(d.b, row, h_off + j)] * arena[at_view(d.a, k_row, 2u * D + h_off + j)];
                }
                float e = exp(dot * d.p0 - max_s);
                sum_e += e;
                sum_ep += e * dp;
            }
            float d_mean = sum_ep / sum_e;
            float acc = 0.0f;
            for (uint k_pos = 0u; k_pos <= pos; k_pos++) {
                float dot = 0.0f;
                float dp = 0.0f;
                uint k_row = b_base + k_pos;
                for (uint j = 0u; j < Dh; j++) {
                    dot += arena[at_view(d.a, row, h_off + j)] * arena[at_view(d.a, k_row, D + h_off + j)];
                    dp += arena[at_view(d.b, row, h_off + j)] * arena[at_view(d.a, k_row, 2u * D + h_off + j)];
                }
                float p = exp(dot * d.p0 - max_s) / sum_e;
                float ds = p * (dp - d_mean) * d.p0;
                acc += ds * arena[at_view(d.a, k_row, D + c)];
            }
            value = acc;
        } else {
            // dK[b, pos, c] (part==1) or dV[b, pos, c] (part==2): sum over q_pos >= pos
            float acc = 0.0f;
            for (uint q_pos = pos; q_pos < T; q_pos++) {
                uint q_row = b_base + q_pos;
                float max_s = -INFINITY;
                for (uint kp = 0u; kp <= q_pos; kp++) {
                    float dot = 0.0f;
                    uint kr = b_base + kp;
                    for (uint j = 0u; j < Dh; j++)
                        dot += arena[at_view(d.a, q_row, h_off + j)] * arena[at_view(d.a, kr, D + h_off + j)];
                    dot *= d.p0;
                    if (dot > max_s) max_s = dot;
                }
                float sum_e = 0.0f;
                float sum_ep = 0.0f;
                float s_pos = 0.0f;
                float dp_pos = 0.0f;
                for (uint kp = 0u; kp <= q_pos; kp++) {
                    float dot = 0.0f;
                    float dp = 0.0f;
                    uint kr = b_base + kp;
                    for (uint j = 0u; j < Dh; j++) {
                        dot += arena[at_view(d.a, q_row, h_off + j)] * arena[at_view(d.a, kr, D + h_off + j)];
                        if (part == 1u)
                            dp += arena[at_view(d.b, q_row, h_off + j)] * arena[at_view(d.a, kr, 2u * D + h_off + j)];
                    }
                    float s = dot * d.p0;
                    float e = exp(s - max_s);
                    sum_e += e;
                    if (part == 1u) sum_ep += e * dp;
                    if (kp == pos) { s_pos = s; dp_pos = dp; }
                }
                float p_pos = exp(s_pos - max_s) / sum_e;
                if (part == 2u) {
                    acc += p_pos * arena[at_view(d.b, q_row, c)];
                } else {
                    float ds = p_pos * (dp_pos - sum_ep / sum_e) * d.p0;
                    acc += ds * arena[at_view(d.a, q_row, c)];
                }
            }
            value = acc;
        }
    } else {
        float x = arena[at_view(d.a, row, col)];
        if (op == 0u) value = x;
        else if (op == 1u) value = x + arena[at_view(d.b, row, col)];
        else if (op == 2u) value = x * arena[at_view(d.b, row, col)];
        else if (op == 3u) value = x * d.p0;
        else if (op == 4u) value = (x > 0.0f) ? x : 0.0f;
        else if (op == 5u) value = (x > 0.0f) ? arena[at_view(d.b, row, col)] : 0.0f;
        else if (op == 10u) value = 1.0f / (sqrt(x) + d.p3);
        else if (op == 11u) value = d.p1 * x + (1.0f - d.p1) * arena[at_view(d.b, row, col)];
        else if (op == 12u) {
            float y = arena[at_view(d.b, row, col)];
            value = d.p2 * x + (1.0f - d.p2) * y * y;
        } else if (op == 13u) {
            float mean = arena[at_view(d.b, row, col)] / d.p4;
            float variance = arena[at_view(d.c, row, col)] / d.p5;
            float w_dec = (d.p1 > 0.0f) ? (x * (1.0f - d.p0 * d.p1)) : x;
            value = w_dec - (d.p0 * mean) / (sqrt(variance) + d.p3);
        } else if (op == 16u) {
            float norm = sqrt(arena[at_view(d.b, 0u, 0u)]);
            float factor = (norm > d.p0) ? (d.p0 / norm) : 1.0f;
            value = x * factor;
        } else if (op == 17u) {
            value = x - d.p0 * arena[at_view(d.b, row, col)];
        } else if (op == 27u) {
            // Stateless inverted dropout (same mask in fwd & bwd via count=tag, aux_index=seed)
            if (d.p0 <= 0.0f) {
                value = x;
            } else {
                uint h = gid ^ (d.aux_index * 2654435761u) ^ (d.count * 2246822519u);
                h ^= h >> 16u;
                h *= 0x7feb352du;
                h ^= h >> 15u;
                h *= 0x846ca68bu;
                h ^= h >> 16u;
                float u = float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
                value = (u >= d.p0) ? (x / (1.0f - d.p0)) : 0.0f;
            }
        }
    }
    store_checked(arena, d.dest, row, col, value, fault);
}

inline uint conv_xi(ConvDims d, uint n, uint c, uint y, uint x) {
    return d.a_offset + ((n * d.ci + c) * d.h + y) * d.w + x;
}
inline uint conv_yi(ConvDims d, uint base, uint n, uint c, uint y, uint x) {
    return base + ((n * d.co + c) * d.h + y) * d.w + x;
}
inline uint conv_wi(ConvDims d, uint o, uint c, uint y, uint x) {
    return d.b_offset + ((o * d.ci + c) * d.k + y) * d.k + x;
}

kernel void conv_f32(
    device float *arena [[buffer(0)]],
    constant ConvDims &d [[buffer(1)]],
    device atomic_uint *fault [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= d.total) return;
    int p = int(d.k / 2u);
    float sum = 0.0f;

    if (d.op == 0u) {
        uint x = i % d.w;
        uint y = (i / d.w) % d.h;
        uint o = (i / (d.w * d.h)) % d.co;
        uint n = i / (d.w * d.h * d.co);
        sum = arena[d.bias_offset + o];
        for (uint c = 0; c < d.ci; c++) {
            for (uint ky = 0; ky < d.k; ky++) {
                for (uint kx = 0; kx < d.k; kx++) {
                    int yy = int(y) + int(ky) - p;
                    int xx = int(x) + int(kx) - p;
                    if (yy >= 0 && yy < int(d.h) && xx >= 0 && xx < int(d.w)) {
                        sum += arena[conv_xi(d, n, c, uint(yy), uint(xx))] * arena[conv_wi(d, o, c, ky, kx)];
                    }
                }
            }
        }
    } else if (d.op == 1u) {
        uint x = i % d.w;
        uint y = (i / d.w) % d.h;
        uint c = (i / (d.w * d.h)) % d.ci;
        uint n = i / (d.w * d.h * d.ci);
        for (uint o = 0; o < d.co; o++) {
            for (uint ky = 0; ky < d.k; ky++) {
                for (uint kx = 0; kx < d.k; kx++) {
                    int yy = int(y) + p - int(ky);
                    int xx = int(x) + p - int(kx);
                    if (yy >= 0 && yy < int(d.h) && xx >= 0 && xx < int(d.w)) {
                        sum += arena[conv_yi(d, d.a_offset, n, o, uint(yy), uint(xx))] * arena[conv_wi(d, o, c, ky, kx)];
                    }
                }
            }
        }
    } else if (d.op == 2u) {
        uint kx = i % d.k;
        uint ky = (i / d.k) % d.k;
        uint c = (i / (d.k * d.k)) % d.ci;
        uint o = i / (d.k * d.k * d.ci);
        for (uint n = 0; n < d.n; n++) {
            for (uint y = 0; y < d.h; y++) {
                for (uint x = 0; x < d.w; x++) {
                    int yy = int(y) + int(ky) - p;
                    int xx = int(x) + int(kx) - p;
                    if (yy >= 0 && yy < int(d.h) && xx >= 0 && xx < int(d.w)) {
                        sum += arena[conv_xi(d, n, c, uint(yy), uint(xx))] * arena[conv_yi(d, d.b_offset, n, o, y, x)];
                    }
                }
            }
        }
    } else if (d.op == 3u) {
        for (uint n = 0; n < d.n; n++) {
            for (uint y = 0; y < d.h; y++) {
                for (uint x = 0; x < d.w; x++) {
                    sum += arena[conv_yi(d, d.a_offset, n, i, y, x)];
                }
            }
        }
    } else if (d.op == 4u || d.op == 5u) {
        uint width = (d.op == 4u) ? (d.w / 2u) : d.w;
        uint height = (d.op == 4u) ? (d.h / 2u) : d.h;
        uint x = i % width;
        uint y = (i / width) % height;
        uint c = (i / (width * height)) % d.ci;
        uint n = i / (width * height * d.ci);
        uint px = (d.op == 4u) ? x : (x / 2u);
        uint py = (d.op == 4u) ? y : (y / 2u);
        uint winner = ((n * d.ci + c) * d.h + py * 2u) * d.w + px * 2u;
        float best = arena[d.a_offset + winner];
        for (uint t = 1u; t < 4u; t++) {
            uint at = ((n * d.ci + c) * d.h + py * 2u + t / 2u) * d.w + px * 2u + (t % 2u);
            if (arena[d.a_offset + at] > best) {
                best = arena[d.a_offset + at];
                winner = at;
            }
        }
        if (d.op == 4u) {
            sum = best;
        } else if (i == winner) {
            sum = arena[d.b_offset + ((n * d.ci + c) * (d.h / 2u) + py) * (d.w / 2u) + px];
        }
    } else if (d.op == 6u) {
        uint n = i / d.ci;
        uint c = i % d.ci;
        for (uint y = 0; y < d.h; y++) {
            for (uint x = 0; x < d.w; x++) {
                sum += arena[conv_xi(d, n, c, y, x)];
            }
        }
        sum /= float(d.h * d.w);
    } else {
        sum = arena[d.a_offset + i / (d.h * d.w)] / float(d.h * d.w);
    }

    if (!isfinite(sum)) {
        atomic_store_explicit(fault, 1u, memory_order_relaxed);
    }
    arena[d.out_offset + i] = sum;
}

// Fast 256-thread threadgroup kernels for O(N*D) row reductions and O(B*H*T^2*Dh) causal MHA
kernel void row_fast_f32(
    device float *arena [[buffer(0)]],
    constant PointDims &d [[buffer(1)]],
    device atomic_uint *fault [[buffer(2)]],
    device const uint *targets [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s0[256];
    threadgroup float s1[256];
    threadgroup float s_lse[2048];
    threadgroup float s_d[2048];
    uint op = d.op;

    if (op == 14u) {
        // cross_entropy: 1 threadgroup of 256 threads
        float total_loss = 0.0f;
        uint cols = d.a.cols;
        for (uint r = 0u; r < d.a.rows; r++) {
            uint t = targets[d.targets_offset + r];
            if (t == d.ignore_index) continue;
            float hi = -INFINITY;
            for (uint j = tid; j < cols; j += 256u) {
                float x = arena[at_view(d.a, r, j)];
                if (x > hi) hi = x;
            }
            s0[tid] = hi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint off = 128u; off > 0u; off >>= 1u) {
                if (tid < off && s0[tid + off] > s0[tid]) s0[tid] = s0[tid + off];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float highest = s0[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float se = 0.0f;
            float sx = 0.0f;
            for (uint j = tid; j < cols; j += 256u) {
                float x = arena[at_view(d.a, r, j)] - highest;
                se += exp(x);
                sx += x;
            }
            s0[tid] = se;
            s1[tid] = sx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint off = 128u; off > 0u; off >>= 1u) {
                if (tid < off) {
                    s0[tid] += s0[tid + off];
                    s1[tid] += s1[tid + off];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                float logtotal = log(s0[0]);
                float target_loss = logtotal - (arena[at_view(d.a, r, t)] - highest);
                float smooth_loss = logtotal - s1[0] / float(cols);
                total_loss += (1.0f - d.p0) * target_loss + d.p0 * smooth_loss;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            store_checked(arena, d.dest, 0u, 0u, total_loss / float(d.count), fault);
        }
    } else if (op == 15u) {
        // ce_backward: 1 threadgroup per row
        uint r = tg_id;
        uint cols = d.a.cols;
        uint t = targets[d.targets_offset + r];
        if (t == d.ignore_index) {
            for (uint j = tid; j < cols; j += 256u) {
                store_checked(arena, d.dest, r, j, 0.0f, fault);
            }
            return;
        }
        float hi = -INFINITY;
        for (uint j = tid; j < cols; j += 256u) {
            float x = arena[at_view(d.a, r, j)];
            if (x > hi) hi = x;
        }
        s0[tid] = hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off && s0[tid + off] > s0[tid]) s0[tid] = s0[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float highest = s0[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float se = 0.0f;
        for (uint j = tid; j < cols; j += 256u) {
            se += exp(arena[at_view(d.a, r, j)] - highest);
        }
        s0[tid] = se;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_se = 1.0f / s0[0];
        float seed_div = arena[at_view(d.b, 0u, 0u)] / float(d.count);
        float smooth_term = d.p0 / float(cols);
        for (uint j = tid; j < cols; j += 256u) {
            float prob = exp(arena[at_view(d.a, r, j)] - highest) * inv_se;
            float g = prob - smooth_term;
            if (j == t) g -= (1.0f - d.p0);
            store_checked(arena, d.dest, r, j, g * seed_div, fault);
        }
    } else if (op == 20u) {
        // layer_norm: 1 threadgroup per row
        uint r = tg_id;
        uint cols = d.a.cols;
        float sum = 0.0f;
        for (uint j = tid; j < cols; j += 256u) sum += arena[at_view(d.a, r, j)];
        s0[tid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean = s0[0] / float(cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vsum = 0.0f;
        for (uint j = tid; j < cols; j += 256u) {
            float diff = arena[at_view(d.a, r, j)] - mean;
            vsum += diff * diff;
        }
        s0[tid] = vsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(s0[0] / float(cols) + d.p3);
        for (uint j = tid; j < cols; j += 256u) {
            float norm = (arena[at_view(d.a, r, j)] - mean) * inv;
            float outv = norm * arena[at_view(d.b, 0u, j)] + arena[at_view(d.c, 0u, j)];
            store_checked(arena, d.dest, r, j, outv, fault);
        }
    } else if (op == 21u && d.aux_index == 0u) {
        // layer_norm_backward dx: 1 threadgroup per row
        uint r = tg_id;
        uint cols = d.a.cols;
        float sum = 0.0f;
        for (uint j = tid; j < cols; j += 256u) sum += arena[at_view(d.a, r, j)];
        s0[tid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean = s0[0] / float(cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vsum = 0.0f;
        for (uint j = tid; j < cols; j += 256u) {
            float diff = arena[at_view(d.a, r, j)] - mean;
            vsum += diff * diff;
        }
        s0[tid] = vsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(s0[0] / float(cols) + d.p3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = 0.0f;
        float gnm = 0.0f;
        for (uint j = tid; j < cols; j += 256u) {
            float norm_j = (arena[at_view(d.a, r, j)] - mean) * inv;
            float g_j = arena[at_view(d.c, r, j)] * arena[at_view(d.b, 0u, j)];
            gm += g_j;
            gnm += g_j * norm_j;
        }
        s0[tid] = gm;
        s1[tid] = gnm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                s0[tid] += s0[tid + off];
                s1[tid] += s1[tid + off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float g_mean = s0[0] / float(cols);
        float g_norm_mean = s1[0] / float(cols);
        for (uint j = tid; j < cols; j += 256u) {
            float norm_c = (arena[at_view(d.a, r, j)] - mean) * inv;
            float g_c = arena[at_view(d.c, r, j)] * arena[at_view(d.b, 0u, j)];
            store_checked(arena, d.dest, r, j, inv * (g_c - g_mean - norm_c * g_norm_mean), fault);
        }
    } else if (op == 21u && d.aux_index == 1u) {
        // layer_norm_backward dgamma: ceil(D/256) threadgroups of 256 threads
        uint cols = d.a.cols;
        uint col = tg_id * 256u + tid;
        float acc = 0.0f;
        for (uint r = 0u; r < d.a.rows; r++) {
            float sum = 0.0f;
            for (uint j = tid; j < cols; j += 256u) sum += arena[at_view(d.a, r, j)];
            s0[tid] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint off = 128u; off > 0u; off >>= 1u) {
                if (tid < off) s0[tid] += s0[tid + off];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float mean = s0[0] / float(cols);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float vsum = 0.0f;
            for (uint j = tid; j < cols; j += 256u) {
                float diff = arena[at_view(d.a, r, j)] - mean;
                vsum += diff * diff;
            }
            s0[tid] = vsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint off = 128u; off > 0u; off >>= 1u) {
                if (tid < off) s0[tid] += s0[tid + off];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float inv = rsqrt(s0[0] / float(cols) + d.p3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (col < cols) {
                float norm = (arena[at_view(d.a, r, col)] - mean) * inv;
                acc += arena[at_view(d.c, r, col)] * norm;
            }
        }
        if (col < cols) {
            store_checked(arena, d.dest, 0u, col, acc, fault);
        }
    } else if (op == 25u) {
        // mha_causal_fwd: 1 threadgroup (4x64) per (b, h), 100% coalesced over Dh <= 64, online softmax
        uint T = d.count;
        uint Dh = d.aux_index;
        uint D = d.n;
        uint H = D / Dh;
        uint b = tg_id / H;
        uint h = tg_id % H;
        uint b_base = b * T;
        uint h_off = h * Dh;
        uint row_lane = tid >> 6u;
        uint d_lane = tid & 63u;
        uint r0 = row_lane << 6u;
        uint steps = (T + 3u) >> 2u;
        for (uint step = 0u; step < steps; step++) {
            uint q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < T);
            uint q_row = b_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY;
            float l_val = 0.0f;
            float o_acc = 0.0f;
            uint max_k = min(T - 1u, (step << 2u) + 3u);
            for (uint k_pos = 0u; k_pos <= max_k; k_pos++) {
                uint k_row = b_base + k_pos;
                bool active = q_valid && (k_pos <= q_pos);
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) s0[r0 + d_lane] += s0[r0 + d_lane + off];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float score = s0[r0] * d.p0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = exp(m_val - m_new);
                    float w = exp(score - m_new);
                    l_val = l_val * alpha + w;
                    if (d_lane < Dh) {
                        float v_val = arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)];
                        o_acc = o_acc * alpha + w * v_val;
                    }
                    m_val = m_new;
                }
            }
            if (q_valid && d_lane < Dh) {
                store_checked(arena, d.dest, q_row, h_off + d_lane, o_acc / l_val, fault);
            }
        }
    } else if (op == 26u) {
        // mha_causal_bwd: 1 threadgroup (4x64) per (b, h), T <= 2048, Dh <= 64, register accum
        uint T = d.count;
        uint Dh = d.aux_index;
        uint D = d.b.cols;
        uint H = D / Dh;
        uint b = tg_id / H;
        uint h = tg_id % H;
        uint b_base = b * T;
        uint h_off = h * Dh;
        uint row_lane = tid >> 6u;
        uint d_lane = tid & 63u;
        uint r0 = row_lane << 6u;
        uint steps = (T + 3u) >> 2u;
        // Pass 1: compute lse[q_pos], d_dot[q_pos], and dQ[q_pos]
        for (uint step = 0u; step < steps; step++) {
            uint q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < T);
            uint q_row = b_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float do_val = (q_valid && d_lane < Dh) ? arena[at_view(d.b, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY;
            float l_val = 0.0f;
            float ep_val = 0.0f;
            uint max_k = min(T - 1u, (step << 2u) + 3u);
            for (uint k_pos = 0u; k_pos <= max_k; k_pos++) {
                uint k_row = b_base + k_pos;
                bool active = q_valid && (k_pos <= q_pos);
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float score = s0[r0] * d.p0;
                float dp = s1[r0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = exp(m_val - m_new);
                    float w = exp(score - m_new);
                    l_val = l_val * alpha + w;
                    ep_val = ep_val * alpha + w * dp;
                    m_val = m_new;
                }
            }
            float lse = m_val + log(l_val);
            float d_mean = ep_val / l_val;
            if (q_valid && d_lane == 0u) {
                s_lse[q_pos] = lse;
                s_d[q_pos] = d_mean;
            }
            float dq_acc = 0.0f;
            for (uint k_pos = 0u; k_pos <= max_k; k_pos++) {
                uint k_row = b_base + k_pos;
                bool active = q_valid && (k_pos <= q_pos);
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float sc_val = s0[r0];
                float dp_val = s1[r0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active && d_lane < Dh) {
                    float p = exp(sc_val * d.p0 - lse);
                    float ds = p * (dp_val - d_mean) * d.p0;
                    dq_acc += ds * k_val;
                }
            }
            if (q_valid && d_lane < Dh) {
                store_checked(arena, d.dest, q_row, h_off + d_lane, dq_acc, fault);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Pass 2: compute dK[k_pos] and dV[k_pos] in registers
        for (uint step = 0u; step < steps; step++) {
            uint k_pos = (step << 2u) + row_lane;
            bool k_valid = (k_pos < T);
            uint k_row = b_base + (k_valid ? k_pos : 0u);
            float k_val = (k_valid && d_lane < Dh) ? arena[at_view(d.a, k_row, D + h_off + d_lane)] : 0.0f;
            float v_val = (k_valid && d_lane < Dh) ? arena[at_view(d.a, k_row, 2u * D + h_off + d_lane)] : 0.0f;
            float dk_acc = 0.0f;
            float dv_acc = 0.0f;
            uint min_q = step << 2u;
            for (uint q_pos = min_q; q_pos < T; q_pos++) {
                uint q_row = b_base + q_pos;
                bool active = k_valid && (q_pos >= k_pos);
                float q_val = (active && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
                float do_val = (active && d_lane < Dh) ? arena[at_view(d.b, q_row, h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float sc_val = s0[r0];
                float dp_val = s1[r0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active && d_lane < Dh) {
                    float p = exp(sc_val * d.p0 - s_lse[q_pos]);
                    float ds = p * (dp_val - s_d[q_pos]) * d.p0;
                    dk_acc += ds * q_val;
                    dv_acc += p * do_val;
                }
            }
            if (k_valid && d_lane < Dh) {
                store_checked(arena, d.dest, k_row, D + h_off + d_lane, dk_acc, fault);
                store_checked(arena, d.dest, k_row, 2u * D + h_off + d_lane, dv_acc, fault);
            }
        }
    } else if (op == 8u) {
        // sum_squares: 1 threadgroup of 256 threads
        uint total = d.a.rows * d.a.cols;
        uint cols = d.a.cols;
        float acc = 0.0f;
        for (uint idx = tid; idx < total; idx += 256u) {
            float x = arena[at_view(d.a, idx / cols, idx % cols)];
            acc += x * x;
        }
        s0[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s0[tid] += s0[tid + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            store_checked(arena, d.dest, 0u, 0u, s0[0], fault);
        }
    } else if (op == 28u) {
        // mha_cross_fwd: a=Q[B*Tq,D], b=KV[B*Tkv,2D] -> dest=O[B*Tq,D]
        // count=Tq, ignore_index=Tkv, aux_index=Dh, p0=1/sqrt(Dh), targets_offset!=0xFFFFFFFF -> mask PAD(0)
        uint Tq = d.count;
        uint Tkv = d.ignore_index;
        uint Dh = d.aux_index;
        uint D = d.n;
        uint H = D / Dh;
        uint b = tg_id / H;
        uint h = tg_id % H;
        uint q_base = b * Tq;
        uint kv_base = b * Tkv;
        uint h_off = h * Dh;
        uint row_lane = tid >> 6u;
        uint d_lane = tid & 63u;
        uint r0 = row_lane << 6u;
        uint steps = (Tq + 3u) >> 2u;
        bool use_mask = (d.targets_offset != 0xFFFFFFFFu);
        for (uint step = 0u; step < steps; step++) {
            uint q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < Tq);
            uint q_row = q_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY;
            float l_val = 0.0f;
            float o_acc = 0.0f;
            for (uint k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) s0[r0 + d_lane] += s0[r0 + d_lane + off];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float score = s0[r0] * d.p0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = exp(m_val - m_new);
                    float w = exp(score - m_new);
                    l_val = l_val * alpha + w;
                    if (d_lane < Dh) {
                        float v_val = arena[at_view(d.b, k_row, D + h_off + d_lane)];
                        o_acc = o_acc * alpha + w * v_val;
                    }
                    m_val = m_new;
                }
            }
            if (q_valid && d_lane < Dh) {
                store_checked(arena, d.dest, q_row, h_off + d_lane, o_acc / l_val, fault);
            }
        }
    } else if (op == 29u) {
        // mha_cross_bwd_q: a=Q[B*Tq,D], b=KV[B*Tkv,2D], c=dO[B*Tq,D] -> dest=dQ[B*Tq,D]
        uint Tq = d.count;
        uint Tkv = d.ignore_index;
        uint Dh = d.aux_index;
        uint D = d.n;
        uint H = D / Dh;
        uint b = tg_id / H;
        uint h = tg_id % H;
        uint q_base = b * Tq;
        uint kv_base = b * Tkv;
        uint h_off = h * Dh;
        uint row_lane = tid >> 6u;
        uint d_lane = tid & 63u;
        uint r0 = row_lane << 6u;
        uint steps = (Tq + 3u) >> 2u;
        bool use_mask = (d.targets_offset != 0xFFFFFFFFu);
        for (uint step = 0u; step < steps; step++) {
            uint q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < Tq);
            uint q_row = q_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float do_val = (q_valid && d_lane < Dh) ? arena[at_view(d.c, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY;
            float l_val = 0.0f;
            float ep_val = 0.0f;
            for (uint k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float score = s0[r0] * d.p0;
                float dp = s1[r0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = exp(m_val - m_new);
                    float w = exp(score - m_new);
                    l_val = l_val * alpha + w;
                    ep_val = ep_val * alpha + w * dp;
                    m_val = m_new;
                }
            }
            float lse = m_val + log(l_val);
            float d_mean = ep_val / l_val;
            float dq_acc = 0.0f;
            for (uint k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float sc_val = s0[r0];
                float dp_val = s1[r0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active && d_lane < Dh) {
                    float p = exp(sc_val * d.p0 - lse);
                    float ds = p * (dp_val - d_mean) * d.p0;
                    dq_acc += ds * k_val;
                }
            }
            if (q_valid && d_lane < Dh) {
                store_checked(arena, d.dest, q_row, h_off + d_lane, dq_acc, fault);
            }
        }
    } else if (op == 30u) {
        // mha_cross_bwd_kv: a=Q[B*Tq,D], b=KV[B*Tkv,2D], c=dO[B*Tq,D] -> dest=dKV[B*Tkv,2D]
        uint Tq = d.count;
        uint Tkv = d.ignore_index;
        uint Dh = d.aux_index;
        uint D = d.a.cols;
        uint H = D / Dh;
        uint b = tg_id / H;
        uint h = tg_id % H;
        uint q_base = b * Tq;
        uint kv_base = b * Tkv;
        uint h_off = h * Dh;
        uint row_lane = tid >> 6u;
        uint d_lane = tid & 63u;
        uint r0 = row_lane << 6u;
        uint q_steps = (Tq + 3u) >> 2u;
        uint kv_steps = (Tkv + 3u) >> 2u;
        bool use_mask = (d.targets_offset != 0xFFFFFFFFu);
        for (uint step = 0u; step < q_steps; step++) {
            uint q_pos = (step << 2u) + row_lane;
            bool q_valid = (q_pos < Tq);
            uint q_row = q_base + (q_valid ? q_pos : 0u);
            float q_val = (q_valid && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
            float do_val = (q_valid && d_lane < Dh) ? arena[at_view(d.c, q_row, h_off + d_lane)] : 0.0f;
            float m_val = -INFINITY;
            float l_val = 0.0f;
            float ep_val = 0.0f;
            for (uint k_pos = 0u; k_pos < Tkv; k_pos++) {
                uint k_row = kv_base + k_pos;
                bool k_pad = use_mask && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
                bool active = q_valid && !k_pad;
                float k_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
                float v_val = (active && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float score = s0[r0] * d.p0;
                float dp = s1[r0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {
                    float m_new = (score > m_val) ? score : m_val;
                    float alpha = exp(m_val - m_new);
                    float w = exp(score - m_new);
                    l_val = l_val * alpha + w;
                    ep_val = ep_val * alpha + w * dp;
                    m_val = m_new;
                }
            }
            if (q_valid && d_lane == 0u) {
                s_lse[q_pos] = m_val + log(l_val);
                s_d[q_pos] = ep_val / l_val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < kv_steps; step++) {
            uint k_pos = (step << 2u) + row_lane;
            bool k_valid = (k_pos < Tkv);
            uint k_row = kv_base + (k_valid ? k_pos : 0u);
            bool k_pad = use_mask && k_valid && (k_pos > 0u) && (targets[d.targets_offset + k_row] == 0u);
            bool k_act = k_valid && !k_pad;
            float k_val = (k_act && d_lane < Dh) ? arena[at_view(d.b, k_row, h_off + d_lane)] : 0.0f;
            float v_val = (k_act && d_lane < Dh) ? arena[at_view(d.b, k_row, D + h_off + d_lane)] : 0.0f;
            float dk_acc = 0.0f;
            float dv_acc = 0.0f;
            for (uint q_pos = 0u; q_pos < Tq; q_pos++) {
                uint q_row = q_base + q_pos;
                float q_val = (k_act && d_lane < Dh) ? arena[at_view(d.a, q_row, h_off + d_lane)] : 0.0f;
                float do_val = (k_act && d_lane < Dh) ? arena[at_view(d.c, q_row, h_off + d_lane)] : 0.0f;
                s0[r0 + d_lane] = q_val * k_val;
                s1[r0 + d_lane] = do_val * v_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint off = 32u; off > 0u; off >>= 1u) {
                    if (d_lane < off) {
                        s0[r0 + d_lane] += s0[r0 + d_lane + off];
                        s1[r0 + d_lane] += s1[r0 + d_lane + off];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float sc_val = s0[r0];
                float dp_val = s1[r0];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k_act && d_lane < Dh) {
                    float p = exp(sc_val * d.p0 - s_lse[q_pos]);
                    float ds = p * (dp_val - s_d[q_pos]) * d.p0;
                    dk_acc += ds * q_val;
                    dv_acc += p * do_val;
                }
            }
            if (k_valid && d_lane < Dh) {
                store_checked(arena, d.dest, k_row, h_off + d_lane, dk_acc, fault);
                store_checked(arena, d.dest, k_row, D + h_off + d_lane, dv_acc, fault);
            }
        }
    }
}
