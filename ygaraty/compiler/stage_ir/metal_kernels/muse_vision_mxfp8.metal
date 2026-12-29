#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Muse-Glimmer-1.5 Vision Tower Metal Kernels (OCP MXFP8 + BF16 LayerNorm/GELU)
// ============================================================================
// MXFP8 layout (group_size = 32):
//   - weight:           uchar [rows, cols] (FP8 E4M3FN)
//   - weight_scale_inv: uchar [rows, cols / 32] (E8M0: scale = 2^(e - 127))

static inline float mv_e4m3_to_f32(uchar b) {
    uint sign = (b & 0x80u) << 24u;
    uint exp  = (b >> 3u) & 0x0Fu;
    uint mant = b & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        float v = float(mant) * 0.001953125f;
        return (b & 0x80u) ? -v : v;
    }
    return as_type<float>(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

static inline float mv_e8m0_to_f32(uchar e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return as_type<float>(0x00400000u); // 2^-127
    return as_type<float>(uint(e) << 23u);           // 2^(e - 127)
}

static inline float mv_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

struct MuseMxfp8Params {
    uint rows;
    uint cols;    // multiple of 32
    uint seqLen;
    uint hasBias;
};

// ---------------------------------------------------------------------------
// 1. MXFP8 Matrix Multiplication (4 rows/TG, optional BF16 bias)
//    Grid: (ceildiv(rows, 4), seqLen, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
kernel void muse_mxfp8_gemm(device const uchar *W [[buffer(0)]],
                            device const uchar *S [[buffer(1)]],
                            device const ushort *Bias [[buffer(2)]],
                            device const float *X [[buffer(3)]],
                            device float *Y [[buffer(4)]],
                            constant MuseMxfp8Params &p [[buffer(5)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint row = tg.x * 4u + sg;
    uint tok = tg.y;
    if (row >= p.rows || tok >= p.seqLen) return;

    uint n_blks = p.cols >> 5u;
    device const uchar *w_row = W + ulong(row) * p.cols;
    device const uchar *s_row = S + ulong(row) * n_blks;
    device const float *x_tok = X + ulong(tok) * p.cols;

    float acc = 0.0f;
    for (uint blk = lane; blk < n_blks; blk += 32u) {
        float sc = mv_e8m0_to_f32(s_row[blk]);
        uint base = blk << 5u;
        float blk_sum = 0.0f;
        for (uint j = 0u; j < 32u; ++j) {
            blk_sum = fma(mv_e4m3_to_f32(w_row[base + j]), x_tok[base + j], blk_sum);
        }
        acc = fma(blk_sum, sc, acc);
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        if (p.hasBias != 0u) total += mv_bf16_to_f32(Bias[row]);
        Y[ulong(tok) * p.rows + row] = total;
    }
}
