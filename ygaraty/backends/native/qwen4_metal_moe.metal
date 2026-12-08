// Native Apple Silicon Metal routed MoE kernels for Qwen4-35B-A3B.
// Supports IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S, and Q4_K using:
//   - 32-lane simd_sum() hardware reductions (zero threadgroup_barrier)
//   - constant-cache uchar4/char4 LUTs (all 5 IQ tables fit in 32 KB L1)
//   - fused gate+up+SiLU and weighted 8-expert down projection in 1 MTLCommandBuffer.
#include "qwen4_metal_iq_tables.h"

static inline half load_half(const device uchar *p) {
    uint16_t h = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    return as_type<half>(h);
}

static inline uint32_t load_u32(const device uchar *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static inline float4 sign4(uint32_t mask) {
    return float4(
        (mask & 1u) ? -1.0f : 1.0f,
        (mask & 2u) ? -1.0f : 1.0f,
        (mask & 4u) ? -1.0f : 1.0f,
        (mask & 8u) ? -1.0f : 1.0f
    );
}

// ---- Subblock (32-element) dot product helpers ----

static inline float dot_sub_IQ3_S(const device uchar *base, uint sub, const device float *x) {
    float d = float(load_half(base));
    uint sc = (base[106 + (sub >> 1)] >> ((sub & 1u) * 4u)) & 15u;
    float db = d * float(1u + 2u * sc);
    uint qh = base[66 + sub];
    const device uchar *qs = base + 2 + sub * 8;
    const device uchar *sg = base + 74 + sub * 4;
    float acc = 0.0f;
    for (uint q = 0; q < 8; q++) {
        uint idx = uint(qs[q]) | (((qh >> q) & 1u) << 8);
        uchar4 g4 = as_type<uchar4>(IQ3_S_LUT[idx]);
        uint s4 = (sg[q >> 1] >> ((q & 1u) * 4u)) & 15u;
        float4 xv = *(const device float4 *)(x + q * 4);
        acc += dot(float4(g4) * sign4(s4), xv);
    }
    return db * acc;
}

static inline float dot_sub_IQ3_XXS(const device uchar *base, uint sub, const device float *x) {
    float d = float(load_half(base));
    uint32_t s = load_u32(base + 66 + sub * 4);
    float db = d * (0.5f + float(s >> 28u)) * 0.5f;
    const device uchar *qs = base + 2 + sub * 8;
    float acc = 0.0f;
    for (uint q = 0; q < 8; q++) {
        uchar4 g4 = as_type<uchar4>(IQ3_XXS_LUT[qs[q]]);
        uint b7 = (s >> ((q >> 1) * 7u)) & 127u;
        uint sg8 = b7 | ((popcount(b7) & 1u) << 7u);
        uint s4 = (sg8 >> ((q & 1u) * 4u)) & 15u;
        float4 xv = *(const device float4 *)(x + q * 4);
        acc += dot(float4(g4) * sign4(s4), xv);
    }
    return db * acc;
}

static inline float dot_sub_IQ2_S(const device uchar *base, uint sub, const device float *x) {
    float d = float(load_half(base)) * 0.25f;
    uint scb = base[74 + sub];
    float db0 = d * (0.5f + float(scb & 15u));
    float db1 = d * (0.5f + float(scb >> 4u));
    uint qh = base[66 + sub];
    float acc = 0.0f;
    for (uint q = 0; q < 4; q++) {
        uint g = sub * 4 + q;
        uint idx = (uint(base[2 + g]) | (((qh >> (q * 2u)) & 3u) << 8)) * 2u;
        uint sg = base[34 + g];
        float db = (q >= 2u) ? db1 : db0;
        char4 c0 = as_type<char4>(IQ2_S_LUT[idx]);
        char4 c1 = as_type<char4>(IQ2_S_LUT[idx + 1]);
        float4 x0 = *(const device float4 *)(x + q * 8);
        float4 x1 = *(const device float4 *)(x + q * 8 + 4);
        float sAcc = dot(float4(c0) * sign4(sg), x0) + dot(float4(c1) * sign4(sg >> 4u), x1);
        acc += db * sAcc;
    }
    return acc;
}

static inline float dot_sub_IQ2_XS(const device uchar *base, uint sub, const device float *x) {
    float d = float(load_half(base)) * 0.25f;
    uint scb = base[66 + sub];
    float db0 = d * (0.5f + float(scb & 15u));
    float db1 = d * (0.5f + float(scb >> 4u));
    float acc = 0.0f;
    for (uint q = 0; q < 4; q++) {
        uint g = sub * 4 + q;
        uint qv = uint(base[2 + g * 2]) | (uint(base[3 + g * 2]) << 8);
        uint idx = (qv & 511u) * 2u;
        uint b7 = qv >> 9u;
        uint sg = b7 | ((popcount(b7) & 1u) << 7u);
        float db = (q >= 2u) ? db1 : db0;
        char4 c0 = as_type<char4>(IQ2_XS_LUT[idx]);
        char4 c1 = as_type<char4>(IQ2_XS_LUT[idx + 1]);
        float4 x0 = *(const device float4 *)(x + q * 8);
        float4 x1 = *(const device float4 *)(x + q * 8 + 4);
        float sAcc = dot(float4(c0) * sign4(sg), x0) + dot(float4(c1) * sign4(sg >> 4u), x1);
        acc += db * sAcc;
    }
    return acc;
}

static inline float dot_sub_IQ2_XXS(const device uchar *base, uint sub, const device float *x) {
    float d = float(load_half(base)) * 0.25f;
    uint32_t s = load_u32(base + 2 + sub * 8 + 4);
    float db = d * (0.5f + float(s >> 28u));
    float acc = 0.0f;
    for (uint q = 0; q < 4; q++) {
        uint idx = uint(base[2 + sub * 8 + q]) * 2u;
        uint b7 = (s >> (q * 7u)) & 127u;
        uint sg = b7 | ((popcount(b7) & 1u) << 7u);
        char4 c0 = as_type<char4>(IQ2_XXS_LUT[idx]);
        char4 c1 = as_type<char4>(IQ2_XXS_LUT[idx + 1]);
        float4 x0 = *(const device float4 *)(x + q * 8);
        float4 x1 = *(const device float4 *)(x + q * 8 + 4);
        acc += dot(float4(c0) * sign4(sg), x0) + dot(float4(c1) * sign4(sg >> 4u), x1);
    }
    return db * acc;
}

static inline float dot_sub_IQ1_M(const device uchar *base, uint sub, const device float *x) {
    uint16_t bits = 0;
    for (uint bk = 0; bk < 4; bk++) {
        bits |= uint16_t(base[49 + bk * 2] >> 4u) << (bk * 4u);
    }
    float d = float(as_type<half>(bits));
    uint scw = uint(base[48 + (sub >> 1) * 2]) | (uint(base[49 + (sub >> 1) * 2]) << 8);
    uint scSh = (sub & 1u) * 6u;
    float db0 = d * float(2u * ((scw >> scSh) & 7u) + 1u);
    float db1 = d * float(2u * ((scw >> (scSh + 3u)) & 7u) + 1u);
    float acc = 0.0f;
    for (uint q = 0; q < 4; q++) {
        uint g = sub * 4 + q;
        uint h = (base[32 + (g >> 1)] >> ((g & 1u) * 4u)) & 15u;
        uint idx = (uint(base[g]) | ((h & 7u) << 8)) * 2u;
        float delta = (h & 8u) ? -0.125f : 0.125f;
        float db = (q >= 2u) ? db1 : db0;
        char4 c0 = as_type<char4>(IQ1_M_LUT[idx]);
        char4 c1 = as_type<char4>(IQ1_M_LUT[idx + 1]);
        float4 x0 = *(const device float4 *)(x + q * 8);
        float4 x1 = *(const device float4 *)(x + q * 8 + 4);
        float sAcc = dot(float4(c0) + delta, x0) + dot(float4(c1) + delta, x1);
        acc += db * sAcc;
    }
    return acc;
}

static inline float dot_sub_IQ1_S(const device uchar *base, uint sub, const device float *x) {
    float d = float(load_half(base));
    uint h = uint(base[34 + sub * 2]) | (uint(base[35 + sub * 2]) << 8);
    float db = d * float(2u * ((h >> 12u) & 7u) + 1u);
    float delta = (h & 32768u) ? -0.125f : 0.125f;
    float acc = 0.0f;
    for (uint q = 0; q < 4; q++) {
        uint g = sub * 4 + q;
        uint idx = (uint(base[2 + g]) | (((h >> (q * 3u)) & 7u) << 8)) * 2u;
        char4 c0 = as_type<char4>(IQ1_M_LUT[idx]);
        char4 c1 = as_type<char4>(IQ1_M_LUT[idx + 1]);
        float4 x0 = *(const device float4 *)(x + q * 8);
        float4 x1 = *(const device float4 *)(x + q * 8 + 4);
        acc += dot(float4(c0) + delta, x0) + dot(float4(c1) + delta, x1);
    }
    return db * acc;
}

static inline float dot_sub_Q4_K(const device uchar *base, uint sub, const device float *x) {
    float d = float(load_half(base));
    float dm = float(load_half(base + 2));
    const device uchar *sc = base + 4;
    uint s_i, m_i;
    if (sub < 4u) {
        s_i = sc[sub] & 63u;
        m_i = sc[sub + 4] & 63u;
    } else {
        uint k = sub - 4u;
        s_i = (sc[k + 8] & 15u) | ((sc[k] >> 6u) << 4u);
        m_i = (sc[k + 8] >> 4u) | ((sc[k + 4] >> 6u) << 4u);
    }
    float ds = d * float(s_i);
    float dmin = dm * float(m_i);
    const device uchar *qs = base + 16 + (sub >> 1) * 32;
    uint shift = (sub & 1u) * 4u;
    float acc = 0.0f;
    float xsum = 0.0f;
    for (uint i = 0; i < 32; i += 4) {
        float4 qv = float4(
            float((qs[i] >> shift) & 15u),
            float((qs[i + 1] >> shift) & 15u),
            float((qs[i + 2] >> shift) & 15u),
            float((qs[i + 3] >> shift) & 15u)
        );
        float4 xv = *(const device float4 *)(x + i);
        acc += dot(qv, xv);
        xsum += xv.x + xv.y + xv.z + xv.w;
    }
    return ds * acc - dmin * xsum;
}

struct MoeParams {
    uint32_t gateRowBytes;
    uint32_t gateExpBytes;
    uint32_t upRowBytes;
    uint32_t upExpBytes;
    uint32_t downRowBytes;
    uint32_t downExpBytes;
    uint32_t tokens;
    uint32_t pad;
};

// Macro generating fused gate+up, separate gate/up, and down kernels for each quant kind.
// Gate+Up: grid = (128, 8, tokens), threadgroup = (32, 4, 1) -> 4 rows/TG, 1 simdgroup/row.
// Down:    grid = (512, 1, tokens), threadgroup = (32, 4, 1) -> 4 rows/TG, 1 simdgroup/row (16 lanes active).
#define DEFINE_MOE_KERNELS(KIND, BLK_BYTES) \
kernel void moe_fgu_##KIND( \
    const device uchar *Wg [[buffer(0)]], \
    const device uchar *Wu [[buffer(1)]], \
    const device float *x [[buffer(2)]], \
    const device uint32_t *topIds [[buffer(3)]], \
    device float *mid [[buffer(4)]], \
    constant MoeParams &p [[buffer(5)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    uint row = tg.x * 4u + sg; \
    uint slot = tg.y; \
    uint t = tg.z; \
    uint e = topIds[t * 8u + slot]; \
    const device uchar *rg = Wg + uint64_t(e) * p.gateExpBytes + uint64_t(row) * p.gateRowBytes; \
    const device uchar *ru = Wu + uint64_t(e) * p.upExpBytes + uint64_t(row) * p.upRowBytes; \
    const device float *xt = x + t * 2048u; \
    float accG = 0.0f, accU = 0.0f; \
    for (uint it = lane; it < 64u; it += 32u) { \
        uint sb = it >> 3u; uint sub = it & 7u; \
        uint off = sb * (BLK_BYTES##u); \
        const device float *xs = xt + it * 32u; \
        accG += dot_sub_##KIND(rg + off, sub, xs); \
        accU += dot_sub_##KIND(ru + off, sub, xs); \
    } \
    float vg = simd_sum(accG); \
    float vu = simd_sum(accU); \
    if (lane == 0u) { \
        mid[(t * 8u + slot) * 512u + row] = (vg / (1.0f + exp(-vg))) * vu; \
    } \
} \
kernel void moe_gate_##KIND( \
    const device uchar *Wg [[buffer(0)]], \
    const device float *x [[buffer(1)]], \
    const device uint32_t *topIds [[buffer(2)]], \
    device float *mid [[buffer(3)]], \
    constant MoeParams &p [[buffer(4)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    uint row = tg.x * 4u + sg; \
    uint slot = tg.y; \
    uint t = tg.z; \
    uint e = topIds[t * 8u + slot]; \
    const device uchar *rg = Wg + uint64_t(e) * p.gateExpBytes + uint64_t(row) * p.gateRowBytes; \
    const device float *xt = x + t * 2048u; \
    float accG = 0.0f; \
    for (uint it = lane; it < 64u; it += 32u) { \
        uint sb = it >> 3u; uint sub = it & 7u; \
        accG += dot_sub_##KIND(rg + sb * (BLK_BYTES##u), sub, xt + it * 32u); \
    } \
    float vg = simd_sum(accG); \
    if (lane == 0u) { \
        mid[(t * 8u + slot) * 512u + row] = vg / (1.0f + exp(-vg)); \
    } \
} \
kernel void moe_up_##KIND( \
    const device uchar *Wu [[buffer(0)]], \
    const device float *x [[buffer(1)]], \
    const device uint32_t *topIds [[buffer(2)]], \
    device float *mid [[buffer(3)]], \
    constant MoeParams &p [[buffer(4)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    uint row = tg.x * 4u + sg; \
    uint slot = tg.y; \
    uint t = tg.z; \
    uint e = topIds[t * 8u + slot]; \
    const device uchar *ru = Wu + uint64_t(e) * p.upExpBytes + uint64_t(row) * p.upRowBytes; \
    const device float *xt = x + t * 2048u; \
    float accU = 0.0f; \
    for (uint it = lane; it < 64u; it += 32u) { \
        uint sb = it >> 3u; uint sub = it & 7u; \
        accU += dot_sub_##KIND(ru + sb * (BLK_BYTES##u), sub, xt + it * 32u); \
    } \
    float vu = simd_sum(accU); \
    if (lane == 0u) { \
        uint idx = (t * 8u + slot) * 512u + row; \
        mid[idx] = mid[idx] * vu; \
    } \
} \
kernel void moe_down_##KIND( \
    const device uchar *Wd [[buffer(0)]], \
    const device float *mid [[buffer(1)]], \
    const device uint32_t *topIds [[buffer(2)]], \
    const device float *topWeights [[buffer(3)]], \
    device float *out [[buffer(4)]], \
    constant MoeParams &p [[buffer(5)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    uint row = tg.x * 4u + sg; \
    uint t = tg.z; \
    float total = 0.0f; \
    if (lane < 16u) { \
        uint sb = lane >> 3u; uint sub = lane & 7u; \
        uint off = sb * (BLK_BYTES##u); \
        for (uint slot = 0u; slot < 8u; slot++) { \
            uint e = topIds[t * 8u + slot]; \
            float wScale = topWeights[t * 8u + slot]; \
            const device uchar *rd = Wd + uint64_t(e) * p.downExpBytes + uint64_t(row) * p.downRowBytes; \
            const device float *xm = mid + (t * 8u + slot) * 512u + lane * 32u; \
            total += wScale * dot_sub_##KIND(rd + off, sub, xm); \
        } \
    } \
    float sum = simd_sum(total); \
    if (lane == 0u) { \
        out[t * 2048u + row] = sum; \
    } \
}

static inline float dot_sub_Q4_0(const device uchar *blk, uint sub, const device float *x) {
    const device uchar *b = blk + sub * 18u;
    float d = float(as_type<half>(uint16_t(uint16_t(b[0]) | (uint16_t(b[1]) << 8))));
    float s = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
        uchar q = b[2u + i];
        s += (float(int(q & 15u) - 8) * x[i] + float(int(q >> 4u) - 8) * x[16u + i]);
    }
    return d * s;
}

DEFINE_MOE_KERNELS(IQ3_S, 110)
DEFINE_MOE_KERNELS(IQ3_XXS, 98)
DEFINE_MOE_KERNELS(IQ2_S, 82)
DEFINE_MOE_KERNELS(IQ2_XS, 74)
DEFINE_MOE_KERNELS(IQ2_XXS, 66)
DEFINE_MOE_KERNELS(IQ1_M, 56)
DEFINE_MOE_KERNELS(IQ1_S, 50)
DEFINE_MOE_KERNELS(Q4_K, 144)
DEFINE_MOE_KERNELS(Q4_0, 144)
