#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Muse-Glimmer-1.5 DFlash-2 Speculative Drafter Metal Kernels
// ============================================================================

static inline float df_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

static inline float df_group_sum128(float v, uint tid, threadgroup float *sums) {
    float part = simd_sum(v);
    if ((tid & 31u) == 0u) sums[tid >> 5u] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sums[0] + sums[1] + sums[2] + sums[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// ---------------------------------------------------------------------------
// 1. BF16 RMSNorm (supports standard w when weightOffset=0 or 1+w when 1)
//    Grid: (rows, 1, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct DfNormParams {
    uint hidden;
    uint rows;
    float eps;
    float weightOffset;
};

kernel void df_rms_norm_bf16(device const float *src [[buffer(0)]],
                             device const ushort *w [[buffer(1)]],
                             device float *dst [[buffer(2)]],
                             constant DfNormParams &p [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= p.rows) return;
    device const float *x = src + ulong(tg) * p.hidden;
    device float *y = dst + ulong(tg) * p.hidden;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 128u) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrt(df_group_sum128(sq, tid, sums) / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 128u) {
        y[i] = x[i] * inv * (p.weightOffset + df_bf16_to_f32(w[i]));
    }
}

// ---------------------------------------------------------------------------
// 2. Per-Head BF16 RMSNorm + NEOX RoPE (in-place on Q or K)
//    Grid: (heads, rows, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct DfHeadNormRopeParams {
    uint heads;
    uint headDim;
    uint rows;
    uint pos0;
    float eps;
    float ropeTheta;
    float weightOffset;
    uint pad0;
};

kernel void df_head_norm_rope_bf16(device float *X [[buffer(0)]],
                                   device const ushort *w [[buffer(1)]],
                                   constant DfHeadNormRopeParams &p [[buffer(2)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint h = tg.x;
    uint r = tg.y;
    if (h >= p.heads || r >= p.rows) return;
    uint hd = p.headDim;
    uint half_hd = hd >> 1u;
    device float *x = X + (ulong(r) * p.heads + h) * hd;
    threadgroup float sums[4];
    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 128u) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrt(df_group_sum128(sq, tid, sums) / float(hd) + p.eps);
    float pos = float(p.pos0 + r);
    for (uint i = tid; i < half_hd; i += 128u) {
        float a = x[i] * inv * (p.weightOffset + df_bf16_to_f32(w[i]));
        float b = x[i + half_hd] * inv * (p.weightOffset + df_bf16_to_f32(w[i + half_hd]));
        float freq = pow(p.ropeTheta, -2.0f * float(i) / float(hd));
        float ang = pos * freq;
        float c = cos(ang), s = sin(ang);
        x[i]           = a * c - b * s;
        x[i + half_hd] = a * s + b * c;
    }
}

// ---------------------------------------------------------------------------
// 3. BF16 GEMM (simdgroup_half8x8, BM=32, BN=16, BK=32) for conv proj & selector proj
//    Grid: (ceildiv(rows, 32), ceildiv(seqLen, 16), 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct DfGemmParams {
    uint rows;
    uint cols;
    uint seqLen;
    uint dstStride;
};

kernel void df_bf16_gemm(device const ushort *W [[buffer(0)]],
                         device const float *X [[buffer(1)]],
                         device float *Y [[buffer(2)]],
                         constant DfGemmParams &p [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    uint row_base = tg.x * 32u;
    uint t_base = tg.y * 16u;
    if (row_base >= p.rows || t_base >= p.seqLen) return;

    uint sg = tid >> 5u;
    threadgroup half W_tile[32][32];
    threadgroup half X_tile[32][16];
    threadgroup float C_tile[32][16];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.cols; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint lr = idx >> 5u;
            uint lk = idx & 31u;
            uint r = row_base + lr;
            uint col = k0 + lk;
            W_tile[lr][lk] = (r < p.rows && col < p.cols)
                ? half(df_bf16_to_f32(W[ulong(r) * p.cols + col]))
                : half(0.0f);
        }
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lk = idx >> 4u;
            uint lt = idx & 15u;
            uint tok = t_base + lt;
            uint col = k0 + lk;
            X_tile[lk][lt] = (tok < p.seqLen && col < p.cols)
                ? half(X[ulong(tok) * p.cols + col])
                : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a_frag, b0_frag, b1_frag;
            simdgroup_load(a_frag, &W_tile[sg * 8u][ks], 32);
            simdgroup_load(b0_frag, &X_tile[ks][0], 16);
            simdgroup_load(b1_frag, &X_tile[ks][8], 16);
            simdgroup_multiply_accumulate(acc0, a_frag, b0_frag, acc0);
            simdgroup_multiply_accumulate(acc1, a_frag, b1_frag, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &C_tile[sg * 8u][0], 16);
    simdgroup_store(acc1, &C_tile[sg * 8u][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lr = idx >> 4u;
        uint lt = idx & 15u;
        uint r = row_base + lr;
        uint tok = t_base + lt;
        if (r < p.rows && tok < p.seqLen) {
            Y[ulong(tok) * p.dstStride + r] = C_tile[lr][lt];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 2-Tap Dynamic Grouped Convolution (BF16 base_kernel + FP32 kp)
//    Grid: (ceildiv(rows * D, 256), 1, 1), Threads: (256, 1, 1)
// ---------------------------------------------------------------------------
struct DfConvParams {
    uint rows;
    uint D;
    uint gs;
    uint kpOff;
    uint baseOff;
    uint G;
    uint pad0;
    uint pad1;
};

kernel void df_conv_bf16(device const float *x [[buffer(0)]],
                         device const float *kp [[buffer(1)]],
                         device const ushort *baseW [[buffer(2)]],
                         device float *y [[buffer(3)]],
                         constant DfConvParams &p [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint total = p.rows * p.D;
    if (i >= total) return;
    uint r = i / p.D;
    uint c = i % p.D;
    uint g = c / p.gs;
    uint kpBase = r * (4u * p.G) + p.kpOff + g;
    float k0 = df_bf16_to_f32(baseW[p.baseOff + c]) + kp[kpBase];
    float k1 = df_bf16_to_f32(baseW[p.baseOff + p.D + c]) + kp[kpBase + p.G];
    float xv = x[i];
    float xp = (r > 0u) ? x[(r - 1u) * p.D + c] : 0.0f;
    y[i] = k0 * xv + k1 * xp;
}

// ---------------------------------------------------------------------------
// 5. FP16 Sliding-Window KV Cache Store
//    Grid: (ceildiv(rows * kvHeads * hd, 256), 1, 1), Threads: (256, 1, 1)
// ---------------------------------------------------------------------------
struct DfKvParams {
    uint rows;
    uint kvHeads;
    uint hd;
    uint cap;
    uint pos0;
    uint p0, p1, p2;
};

kernel void df_kv_store_f16(device const float *kIn [[buffer(0)]],
                            device const float *vIn [[buffer(1)]],
                            device half *kCache [[buffer(2)]],
                            device half *vCache [[buffer(3)]],
                            constant DfKvParams &p [[buffer(4)]],
                            uint i [[thread_position_in_grid]]) {
    uint total = p.rows * p.kvHeads * p.hd;
    if (i >= total) return;
    uint d = i % p.hd;
    uint rh = i / p.hd;
    uint h = rh % p.kvHeads;
    uint r = rh / p.kvHeads;
    uint slot = (p.pos0 + r) % p.cap;
    ulong dst = (ulong(h) * p.cap + slot) * p.hd + d;
    kCache[dst] = half(kIn[i]);
    vCache[dst] = half(vIn[i]);
}

// ---------------------------------------------------------------------------
// 6. Sliding-Window GQA Attention (bidirectional within draft block when causal=0)
//    Grid: (heads, rows, 1), Threads: (128, 1, 1)
// ---------------------------------------------------------------------------
struct DfAttnParams {
    uint rows;
    uint heads;
    uint kvHeads;
    uint hd;
    uint cap;
    uint pos0;
    uint causal;
    float scale;
};

kernel void df_attn_f16(device const float *q [[buffer(0)]],
                        device const half *kCache [[buffer(1)]],
                        device const half *vCache [[buffer(2)]],
                        device float *out [[buffer(3)]],
                        constant DfAttnParams &p [[buffer(4)]],
                        uint2 wg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    uint h = wg.x;
    uint r = wg.y;
    if (h >= p.heads || r >= p.rows) return;
    uint kvh = h / (p.heads / p.kvHeads);
    uint qBase = (r * p.heads + h) * p.hd;
    float qVal = (tid < p.hd) ? q[qBase + tid] : 0.0f;
    uint endPos = (p.causal != 0u) ? (p.pos0 + r) : (p.pos0 + p.rows - 1u);
    uint startPos = (endPos + 1u > p.cap) ? (endPos + 1u - p.cap) : 0u;
    uint len = endPos - startPos + 1u;

    threadgroup float sums[4];
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (uint t = 0u; t < len; ++t) {
        uint slot = (startPos + t) % p.cap;
        ulong kBase = (ulong(kvh) * p.cap + slot) * p.hd;
        float kv = (tid < p.hd) ? float(kCache[kBase + tid]) : 0.0f;
        float sc = df_group_sum128(qVal * kv, tid, sums) * p.scale;
        float mNew = max(m, sc);
        float alpha = exp(m - mNew);
        float beta = exp(sc - mNew);
        float vv = (tid < p.hd) ? float(vCache[kBase + tid]) : 0.0f;
        acc = acc * alpha + beta * vv;
        l = l * alpha + beta;
        m = mNew;
    }
    if (tid < p.hd) {
        out[qBase + tid] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// 7. Residual Add: a[i] += b[i]
// ---------------------------------------------------------------------------
struct DfAddParams {
    uint count;
    uint p0, p1, p2;
};

kernel void df_add(device float *a [[buffer(0)]],
                   device const float *b [[buffer(1)]],
                   constant DfAddParams &p [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i < p.count) a[i] += b[i];
}

// ---------------------------------------------------------------------------
// 8. Two-Pass Top-K Candidate Extractor (K <= 16 over V=202,048 logits)
//    Pass 1 Grid: (R, splits, 1), Threads: (256, 1, 1)
//    Pass 2 Grid: (R, 1, 1),      Threads: (256, 1, 1)
// ---------------------------------------------------------------------------
struct DfTopkParams {
    uint V;
    uint K;
    uint splits;
    uint pad0;
};

kernel void df_topk_pass1(device const float *logits [[buffer(0)]],
                          device float *sc [[buffer(1)]],
                          constant DfTopkParams &p [[buffer(2)]],
                          uint2 wg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint r = wg.x;
    uint g = wg.y;
    uint per = (p.V + p.splits - 1u) / p.splits;
    uint lo = g * per;
    uint hi = min(p.V, lo + per);
    float lv[16];
    uint lidx[16];
    uint m = 0u;
    ulong rowOff = ulong(r) * p.V;
    for (uint i = lo + tid; i < hi; i += 256u) {
        float x = logits[rowOff + i];
        if (m == p.K && (x < lv[p.K - 1u] || (x == lv[p.K - 1u] && i >= lidx[p.K - 1u]))) continue;
        uint at = (m < p.K) ? m : (p.K - 1u);
        if (m < p.K) m++;
        while (at > 0u && (x > lv[at - 1u] || (x == lv[at - 1u] && i < lidx[at - 1u]))) {
            lv[at] = lv[at - 1u];
            lidx[at] = lidx[at - 1u];
            at--;
        }
        lv[at] = x;
        lidx[at] = i;
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    threadgroup uint st[256];
    threadgroup uint win;
    uint outBase = (r * p.splits + g) * (2u * p.K);
    uint head = 0u;
    for (uint k = 0u; k < p.K; ++k) {
        sv[tid] = (head < m) ? lv[head] : -1e30f;
        si[tid] = (head < m) ? lidx[head] : 0xFFFFFFFFu;
        st[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float av = sv[tid], bv = sv[tid + s];
                uint ai = si[tid], bi = si[tid + s];
                if (bv > av || (bv == av && bi < ai)) {
                    sv[tid] = bv;
                    si[tid] = bi;
                    st[tid] = st[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            win = st[0];
            sc[outBase + k] = sv[0];
            sc[outBase + p.K + k] = as_type<float>(si[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win) head++;
    }
}

kernel void df_topk_pass2(device const float *sc [[buffer(0)]],
                          device float *out [[buffer(1)]],
                          constant DfTopkParams &p [[buffer(2)]],
                          uint wg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint r = wg;
    uint total = p.splits * p.K;
    threadgroup float sv[256];
    threadgroup uint si[256];
    threadgroup uint st[256];
    threadgroup uint win;
    float lv[16];
    uint lidx[16];
    uint m = 0u;
    for (uint idx = tid; idx < total; idx += 256u) {
        uint g = idx / p.K;
        uint k = idx % p.K;
        uint inBase = (r * p.splits + g) * (2u * p.K);
        float x = sc[inBase + k];
        uint id = as_type<uint>(sc[inBase + p.K + k]);
        if (m == p.K && (x < lv[p.K - 1u] || (x == lv[p.K - 1u] && id >= lidx[p.K - 1u]))) continue;
        uint at = (m < p.K) ? m : (p.K - 1u);
        if (m < p.K) m++;
        while (at > 0u && (x > lv[at - 1u] || (x == lv[at - 1u] && id < lidx[at - 1u]))) {
            lv[at] = lv[at - 1u];
            lidx[at] = lidx[at - 1u];
            at--;
        }
        lv[at] = x;
        lidx[at] = id;
    }
    uint outBase = r * (2u * p.K);
    uint head = 0u;
    for (uint k = 0u; k < p.K; ++k) {
        sv[tid] = (head < m) ? lv[head] : -1e30f;
        si[tid] = (head < m) ? lidx[head] : 0xFFFFFFFFu;
        st[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float av = sv[tid], bv = sv[tid + s];
                uint ai = si[tid], bi = si[tid + s];
                if (bv > av || (bv == av && bi < ai)) {
                    sv[tid] = bv;
                    si[tid] = bi;
                    st[tid] = st[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            win = st[0];
            out[outBase + k] = sv[0];
            out[outBase + p.K + k] = as_type<float>(si[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win) head++;
    }
}
