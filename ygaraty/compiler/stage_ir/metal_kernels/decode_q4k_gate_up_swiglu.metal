#include <metal_stdlib>
using namespace metal;

// Parameterized fused Q4_K gate+up+SwiGLU kernel with 16-byte threadgroup RMSNorm reduction
// (100% GPU occupancy) and 2-rows/SIMD (8 rows/WG) register reuse.
struct GateUpPush {
    uint layer;
    uint hidden;
    uint intermediate;
    uint _pad;
};

kernel void q4k_gate_up_swiglu(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device const float4 *x [[buffer(2)]],
    device float *hidden_out [[buffer(3)]],
    constant GateUpPush &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = 4u * group + simd;
    if (row >= p.intermediate) return;
    uint k_blocks = p.hidden / 256u;
    uint lane8 = lane & 7u;
    float2 sum = float2(0.0f);
    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        ulong offset = ulong(row * k_blocks + k) * 144u;
        device const uchar *gb = gate + offset, *ub = up + offset;
        device const half *gd = reinterpret_cast<device const half *>(gb);
        device const half *ud = reinterpret_cast<device const half *>(ub);
        float gd0 = float(gd[0]), gd1 = float(gd[1]);
        float ud0 = float(ud[0]), ud1 = float(ud[1]);
        device const uchar *gs = gb + 4, *us = ub + 4;
        #pragma clang loop unroll(full)
        for (uint pr = 0; pr < 4u; ++pr) {
            uint j0 = 2u * pr, j1 = j0 + 1u;
            uint gsc0 = j0 < 4u ? (gs[j0] & 63u) : ((gs[j0 + 4u] & 15u) | ((gs[j0 - 4u] >> 6u) << 4u));
            uint gmn0 = j0 < 4u ? (gs[j0 + 4u] & 63u) : ((gs[j0 + 4u] >> 4u) | ((gs[j0] >> 6u) << 4u));
            uint gsc1 = j1 < 4u ? (gs[j1] & 63u) : ((gs[j1 + 4u] & 15u) | ((gs[j1 - 4u] >> 6u) << 4u));
            uint gmn1 = j1 < 4u ? (gs[j1 + 4u] & 63u) : ((gs[j1 + 4u] >> 4u) | ((gs[j1] >> 6u) << 4u));

            uint usc0 = j0 < 4u ? (us[j0] & 63u) : ((us[j0 + 4u] & 15u) | ((us[j0 - 4u] >> 6u) << 4u));
            uint umn0 = j0 < 4u ? (us[j0 + 4u] & 63u) : ((us[j0 + 4u] >> 4u) | ((us[j0] >> 6u) << 4u));
            uint usc1 = j1 < 4u ? (us[j1] & 63u) : ((us[j1 + 4u] & 15u) | ((us[j1 - 4u] >> 6u) << 4u));
            uint umn1 = j1 < 4u ? (us[j1 + 4u] & 63u) : ((us[j1 + 4u] >> 4u) | ((us[j1] >> 6u) << 4u));

            uchar4 gq = *reinterpret_cast<device const packed_uchar4 *>(gb + 16u + 32u * pr + 4u * lane8);
            uchar4 uq = *reinterpret_cast<device const packed_uchar4 *>(ub + 16u + 32u * pr + 4u * lane8);
            float4 x0 = x[64u * k + 8u * j0 + lane8], x1 = x[64u * k + 8u * j1 + lane8];
            float xs0 = x0.x + x0.y + x0.z + x0.w, xs1 = x1.x + x1.y + x1.z + x1.w;

            sum.x += (gd0 * float(gsc0)) * dot(float4(gq & 15u), x0) - (gd1 * float(gmn0)) * xs0;
            sum.x += (gd0 * float(gsc1)) * dot(float4(gq >> 4u), x1) - (gd1 * float(gmn1)) * xs1;
            sum.y += (ud0 * float(usc0)) * dot(float4(uq & 15u), x0) - (ud1 * float(umn0)) * xs0;
            sum.y += (ud0 * float(usc1)) * dot(float4(uq >> 4u), x1) - (ud1 * float(umn1)) * xs1;
        }
    }
    float2 gu = simd_sum(sum);
    if (lane == 0u) {
        hidden_out[row] = (gu.x / (1.0f + exp(-gu.x))) * gu.y;
    }
}

kernel void q4k_norm_gate_up_swiglu(
    device const uchar *gate [[buffer(0)]],
    device const uchar *up [[buffer(1)]],
    device const float4 *x [[buffer(2)]],
    device float *hidden_out [[buffer(3)]],
    device const float4 *w_norm [[buffer(4)]],
    constant GateUpPush &p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_sq[4];
    uint hidden4 = p.hidden / 4u;
    float sq = 0.0f;
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 v = x[i];
        sq += dot(v, v);
    }
    float s_part = simd_sum(sq);
    if (lane == 0u) sh_sq[simd] = s_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]) / float(p.hidden) + 1e-6f);

    uint row0 = 8u * group + 2u * simd;
    if (row0 >= p.intermediate) return;
    bool has_second = (row0 + 1u < p.intermediate);
    uint row1 = has_second ? (row0 + 1u) : row0;

    uint k_blocks = p.hidden / 256u;
    uint lane8 = lane & 7u;
    float2 sum0 = float2(0.0f), sum1 = float2(0.0f);
    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        ulong off0 = ulong(row0 * k_blocks + k) * 144u;
        ulong off1 = ulong(row1 * k_blocks + k) * 144u;
        device const uchar *gb0 = gate + off0, *ub0 = up + off0;
        device const uchar *gb1 = gate + off1, *ub1 = up + off1;

        device const half *gdA = reinterpret_cast<device const half *>(gb0);
        device const half *udA = reinterpret_cast<device const half *>(ub0);
        device const half *gdB = reinterpret_cast<device const half *>(gb1);
        device const half *udB = reinterpret_cast<device const half *>(ub1);
        float gdA0 = float(gdA[0]), gdA1 = float(gdA[1]);
        float udA0 = float(udA[0]), udA1 = float(udA[1]);
        float gdB0 = float(gdB[0]), gdB1 = float(gdB[1]);
        float udB0 = float(udB[0]), udB1 = float(udB[1]);
        device const uchar *gsA = gb0 + 4, *usA = ub0 + 4;
        device const uchar *gsB = gb1 + 4, *usB = ub1 + 4;

        #pragma clang loop unroll(full)
        for (uint pr = 0; pr < 4u; ++pr) {
            uint j0 = 2u * pr, j1 = j0 + 1u;
            uint idx0 = 64u * k + 8u * j0 + lane8, idx1 = 64u * k + 8u * j1 + lane8;
            float4 x0 = x[idx0] * (inv_rms * w_norm[idx0]);
            float4 x1 = x[idx1] * (inv_rms * w_norm[idx1]);
            float xs0 = x0.x + x0.y + x0.z + x0.w;
            float xs1 = x1.x + x1.y + x1.z + x1.w;

            uint gscA0 = j0 < 4u ? (gsA[j0] & 63u) : ((gsA[j0 + 4u] & 15u) | ((gsA[j0 - 4u] >> 6u) << 4u));
            uint gmnA0 = j0 < 4u ? (gsA[j0 + 4u] & 63u) : ((gsA[j0 + 4u] >> 4u) | ((gsA[j0] >> 6u) << 4u));
            uint gscA1 = j1 < 4u ? (gsA[j1] & 63u) : ((gsA[j1 + 4u] & 15u) | ((gsA[j1 - 4u] >> 6u) << 4u));
            uint gmnA1 = j1 < 4u ? (gsA[j1 + 4u] & 63u) : ((gsA[j1 + 4u] >> 4u) | ((gsA[j1] >> 6u) << 4u));
            uint uscA0 = j0 < 4u ? (usA[j0] & 63u) : ((usA[j0 + 4u] & 15u) | ((usA[j0 - 4u] >> 6u) << 4u));
            uint umnA0 = j0 < 4u ? (usA[j0 + 4u] & 63u) : ((usA[j0 + 4u] >> 4u) | ((usA[j0] >> 6u) << 4u));
            uint uscA1 = j1 < 4u ? (usA[j1] & 63u) : ((usA[j1 + 4u] & 15u) | ((usA[j1 - 4u] >> 6u) << 4u));
            uint umnA1 = j1 < 4u ? (usA[j1 + 4u] & 63u) : ((usA[j1 + 4u] >> 4u) | ((usA[j1] >> 6u) << 4u));

            uchar4 gqA = *reinterpret_cast<device const packed_uchar4 *>(gb0 + 16u + 32u * pr + 4u * lane8);
            uchar4 uqA = *reinterpret_cast<device const packed_uchar4 *>(ub0 + 16u + 32u * pr + 4u * lane8);
            sum0.x += (gdA0 * float(gscA0)) * dot(float4(gqA & 15u), x0) - (gdA1 * float(gmnA0)) * xs0;
            sum0.x += (gdA0 * float(gscA1)) * dot(float4(gqA >> 4u), x1) - (gdA1 * float(gmnA1)) * xs1;
            sum0.y += (udA0 * float(uscA0)) * dot(float4(uqA & 15u), x0) - (udA1 * float(umnA0)) * xs0;
            sum0.y += (udA0 * float(uscA1)) * dot(float4(uqA >> 4u), x1) - (udA1 * float(umnA1)) * xs1;

            uint gscB0 = j0 < 4u ? (gsB[j0] & 63u) : ((gsB[j0 + 4u] & 15u) | ((gsB[j0 - 4u] >> 6u) << 4u));
            uint gmnB0 = j0 < 4u ? (gsB[j0 + 4u] & 63u) : ((gsB[j0 + 4u] >> 4u) | ((gsB[j0] >> 6u) << 4u));
            uint gscB1 = j1 < 4u ? (gsB[j1] & 63u) : ((gsB[j1 + 4u] & 15u) | ((gsB[j1 - 4u] >> 6u) << 4u));
            uint gmnB1 = j1 < 4u ? (gsB[j1 + 4u] & 63u) : ((gsB[j1 + 4u] >> 4u) | ((gsB[j1] >> 6u) << 4u));
            uint uscB0 = j0 < 4u ? (usB[j0] & 63u) : ((usB[j0 + 4u] & 15u) | ((usB[j0 - 4u] >> 6u) << 4u));
            uint umnB0 = j0 < 4u ? (usB[j0 + 4u] & 63u) : ((usB[j0 + 4u] >> 4u) | ((usB[j0] >> 6u) << 4u));
            uint uscB1 = j1 < 4u ? (usB[j1] & 63u) : ((usB[j1 + 4u] & 15u) | ((usB[j1 - 4u] >> 6u) << 4u));
            uint umnB1 = j1 < 4u ? (usB[j1 + 4u] & 63u) : ((usB[j1 + 4u] >> 4u) | ((usB[j1] >> 6u) << 4u));

            uchar4 gqB = *reinterpret_cast<device const packed_uchar4 *>(gb1 + 16u + 32u * pr + 4u * lane8);
            uchar4 uqB = *reinterpret_cast<device const packed_uchar4 *>(ub1 + 16u + 32u * pr + 4u * lane8);
            sum1.x += (gdB0 * float(gscB0)) * dot(float4(gqB & 15u), x0) - (gdB1 * float(gmnB0)) * xs0;
            sum1.x += (gdB0 * float(gscB1)) * dot(float4(gqB >> 4u), x1) - (gdB1 * float(gmnB1)) * xs1;
            sum1.y += (udB0 * float(uscB0)) * dot(float4(uqB & 15u), x0) - (udB1 * float(umnB0)) * xs0;
            sum1.y += (udB0 * float(uscB1)) * dot(float4(uqB >> 4u), x1) - (udB1 * float(umnB1)) * xs1;
        }
    }
    float2 gu0 = simd_sum(sum0);
    float2 gu1 = simd_sum(sum1);
    if (lane == 0u) {
        hidden_out[row0] = (gu0.x / (1.0f + exp(-gu0.x))) * gu0.y;
        if (has_second) {
            hidden_out[row0 + 1u] = (gu1.x / (1.0f + exp(-gu1.x))) * gu1.y;
        }
    }
}
