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
// 24: causal_mask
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
            value = x - (d.p0 * mean) / (sqrt(variance) + d.p3);
        } else if (op == 16u) {
            float norm = sqrt(arena[at_view(d.b, 0u, 0u)]);
            float factor = (norm > d.p0) ? (d.p0 / norm) : 1.0f;
            value = x * factor;
        } else if (op == 17u) {
            value = x - d.p0 * arena[at_view(d.b, row, col)];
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
