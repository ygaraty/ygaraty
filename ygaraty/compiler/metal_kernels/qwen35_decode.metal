#include <metal_stdlib>
using namespace metal;

// All kernels process one token. A recurrent threadgroup owns a value head.
inline float group_sum(float x, uint j, uint width, threadgroup float *scratch) {
    float partial = simd_sum(x);
    if ((j % 32) == 0) scratch[j / 32] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = 0; i < width / 32; ++i) sum += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

kernel void q35_conv(device float *packed [[buffer(0)]], device float *state [[buffer(1)]],
                     device const float *weights [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                     uint c [[thread_position_in_grid]]) {
    if (c >= p.x) return;
    uint rows = p.z ? p.z : 1u;
    uint stride = p.w ? p.w : p.x;
    if (p.y == 4u) {
        float s0 = state[c], s1 = state[p.x + c], s2 = state[2u * p.x + c];
        device const float *w = weights + c * 4u;
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        for (uint r = 0; r < rows; ++r) {
            device float *row_p = packed + ulong(r) * stride;
            float x = row_p[c];
            float sum = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
            s0 = s1;
            s1 = s2;
            s2 = x;
            row_p[c] = sum / (1.0f + exp(-sum));
        }
        state[c] = s0;
        state[p.x + c] = s1;
        state[2u * p.x + c] = s2;
        return;
    }
    for (uint r = 0; r < rows; ++r) {
        device float *row_p = packed + ulong(r) * stride;
        float x = row_p[c], sum = 0;
        for (uint i = 0; i + 1 < p.y; ++i) {
            sum += state[i*p.x+c] * weights[c*p.y+i];
            state[i*p.x+c] = i+2 == p.y ? x : state[(i+1)*p.x+c];
        }
        sum += x * weights[c*p.y+p.y-1];
        row_p[c] = sum / (1.0f + exp(-sum));
    }
}

struct DeltaBatchParams {
    uint kh, vh, d, rows, inStride, outStride, totalRows, pad1;
};

kernel void q35_delta_batch(device const float *packed [[buffer(0)]], device float *state [[buffer(1)]],
                            device const float *a [[buffer(2)]], device const float *dt [[buffer(3)]],
                            device const float *norm [[buffer(4)]], device float *out [[buffer(5)]],
                            constant DeltaBatchParams &p [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
                            uint j [[thread_index_in_threadgroup]]) {
    uint kh = p.kh, vh = p.vh, d = 128u, krow = (h % kh) * d;
    uint conv = (2u * kh + vh) * d, val = vh * d;
    float a_h = a[h], dt_h = dt[h], norm_j = norm[j];
    device float *s = state + (ulong(h) * d * d + j);
    float s_col[128];
    for (uint i = 0; i < 128u; ++i) s_col[i] = s[i * 128u];
    threadgroup float sums[8], qs[128], ks[128];
    for (uint r = 0; r < p.rows; ++r) {
        device const float *prow = packed + ulong(r) * p.inStride;
        device float *orow = out + ulong(r) * p.outStride;
        float q = prow[krow + j], k = prow[kh * d + krow + j];
        qs[j] = q * rsqrt(group_sum(q * q, j, d, sums) + 1e-6f) * rsqrt(float(d));
        ks[j] = k * rsqrt(group_sum(k * k, j, d, sums) + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = prow[conv + val + h] + dt_h;
        float decay = exp(a_h * (max(alpha, 0.f) + log(1.f + exp(-abs(alpha)))));
        float beta = 1.f / (1.f + exp(-prow[conv + val + vh + h]));
        float dot_k = 0.0f;
        for (uint i = 0; i < 128u; ++i) dot_k += s_col[i] * ks[i];
        float update = beta * (prow[2u * kh * d + h * d + j] - decay * dot_k);
        float y = 0.0f;
        for (uint i = 0; i < 128u; ++i) {
            float v = decay * s_col[i] + ks[i] * update;
            s_col[i] = v;
            y += v * qs[i];
        }
        float inv = rsqrt(group_sum(y * y, j, d, sums) / float(d) + 1e-6f);
        float z = prow[conv + h * d + j];
        float val = y * inv * norm_j * (z / (1.f + exp(-z)));
        if (p.pad1) reinterpret_cast<device half *>(out)[ulong(r) * p.outStride + h * d + j] = half(val);
        else orow[h * d + j] = val;
    }
    for (uint i = 0; i < 128u; ++i) s[i * 128u] = s_col[i];
    for (uint r = p.rows; r < p.totalRows; ++r) {
        if (p.pad1) reinterpret_cast<device half *>(out)[ulong(r) * p.outStride + h * d + j] = half(0.0f);
        else out[ulong(r) * p.outStride + h * d + j] = 0.0f;
    }
}

kernel void q35_delta(device const float *packed [[buffer(0)]], device float *state [[buffer(1)]],
                      device const float *a [[buffer(2)]], device const float *dt [[buffer(3)]],
                      device const float *norm [[buffer(4)]], device float *out [[buffer(5)]],
                      constant uint4 &p [[buffer(6)]], uint h [[threadgroup_position_in_grid]],
                      uint j [[thread_index_in_threadgroup]]) {
    uint kh = p.x, vh = p.y, d = p.z, krow = (h % kh)*d;
    uint conv = (2*kh+vh)*d, val = vh*d;
    float q = packed[krow+j], k = packed[kh*d+krow+j];
    threadgroup float sums[8], qs[128], ks[128];
    qs[j] = q * rsqrt(group_sum(q*q,j,d,sums)+1e-6f) * rsqrt(float(d));
    ks[j] = k * rsqrt(group_sum(k*k,j,d,sums)+1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float alpha = packed[conv+val+h] + dt[h];
    float decay = exp(a[h] * (max(alpha,0.f)+log(1.f+exp(-abs(alpha)))));
    float beta = 1.f/(1.f+exp(-packed[conv+val+vh+h]));
    device float *s = state + h*d*d + j;
    float dot_k = 0;
    for (uint i=0; i<d; ++i) dot_k += s[i*d]*ks[i];
    float update = beta*(packed[2*kh*d+h*d+j] - decay*dot_k);
    float y = 0;
    for (uint i=0; i<d; ++i) {
        float v = decay*s[i*d] + ks[i]*update;
        s[i*d] = v;
        y += v*qs[i];
    }
    float inv = rsqrt(group_sum(y*y,j,d,sums)/float(d)+1e-6f);
    float z = packed[conv+h*d+j];
    out[h*d+j] = y*inv*norm[j]*(z/(1.f+exp(-z)));
}

// Normalize and rotate Q and K; cache K,V once per KV head.
struct Attention { uint heads, kvHeads, dim, pos, rotary, capacity; float base; uint pad; };
kernel void q35_qk(device float *packed [[buffer(0)]], device const float *qw [[buffer(1)]],
                   device const float *kw [[buffer(2)]], device half *kv [[buffer(3)]],
                   constant Attention &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint j [[thread_index_in_threadgroup]]) {
    uint h = tg.x, r = tg.y, pos = p.pos + r;
    bool key = h >= p.heads;
    uint head = key ? h-p.heads : h, d = p.dim;
    uint ki = 2*p.heads*d + head*d, vi = ki+p.kvHeads*d;
    device float *row_packed = packed + ulong(r) * p.pad;
    device float *x = row_packed + (key ? ki : head*2*d);
    threadgroup float sums[8], tmp[256];
    float v = x[j];
    float inv = rsqrt(group_sum(v*v,j,d,sums)/float(d)+1e-6f);
    tmp[j] = v*inv*(key ? kw[j] : qw[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = tmp[j];
    if (j < p.rotary) {
        uint half_dim = p.rotary/2, i = j % half_dim;
        float angle = float(pos)*pow(p.base,-float(2*i)/float(p.rotary));
        float cs;
        float sn = sincos(angle, cs);
        v = j < half_dim ? v*cs-tmp[i+half_dim]*sn
                         : v*cs+tmp[i]*sn;
    }
    if (key) {
        ulong idx = (ulong(pos)*p.kvHeads+head)*d+j;
        kv[idx] = half(v);
        kv[idx+ulong(p.capacity)*p.kvHeads*d] = half(row_packed[vi+j]);
    } else x[j] = v;
}

struct QkBatchParams {
    uint heads, kvHeads, dim, pos, rotary, capacity;
    float base;
    uint inStride, rows, pad0, pad1, pad2;
};

kernel void q35_qk_batch(device float *packed [[buffer(0)]], device const float *qw [[buffer(1)]],
                         device const float *kw [[buffer(2)]], device half *kv [[buffer(3)]],
                         constant QkBatchParams &p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint j [[thread_index_in_threadgroup]]) {
    uint h = tg.x, r = tg.y;
    if (r >= p.rows) return;
    uint pos = p.pos + r;
    bool key = h >= p.heads;
    uint head = key ? h - p.heads : h, d = p.dim;
    uint ki = 2u * p.heads * d + head * d, vi = ki + p.kvHeads * d;
    device float *row_packed = packed + ulong(r) * p.inStride;
    device float *x = row_packed + (key ? ki : head * 2u * d);
    threadgroup float sums[8], tmp[256];
    float v = x[j];
    float inv = rsqrt(group_sum(v * v, j, d, sums) / float(d) + 1e-6f);
    tmp[j] = v * inv * (key ? kw[j] : qw[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = tmp[j];
    if (j < p.rotary) {
        uint half_dim = p.rotary / 2u, i = j % half_dim;
        float angle = float(pos) * pow(p.base, -float(2u * i) / float(p.rotary));
        float cs;
        float sn = sincos(angle, cs);
        v = j < half_dim ? v * cs - tmp[i + half_dim] * sn
                         : v * cs + tmp[i] * sn;
    }
    if (key) {
        ulong idx = (ulong(pos) * p.kvHeads + head) * d + j;
        kv[idx] = half(v);
        kv[idx + ulong(p.capacity) * p.kvHeads * d] = half(row_packed[vi + j]);
    } else {
        x[j] = v;
    }
}

struct QkMRoPEBatchParams {
    uint heads, kvHeads, dim, pos, rotary, capacity;
    float base;
    uint inStride, rows, secT, secH, secW;
};

// 3D MRoPE (t, h, w) batch Q/K RMSNorm + RoPE + FP16 KV write for multimodal Qwen3.5 / Qwen4.
// mrope_pos layout: [3 * rows] as (pos_t[0..rows), pos_h[0..rows), pos_w[0..rows)).
kernel void q35_qk_mrope_batch(device float *packed [[buffer(0)]], device const float *qw [[buffer(1)]],
                               device const float *kw [[buffer(2)]], device half *kv [[buffer(3)]],
                               device const uint *mrope_pos [[buffer(4)]],
                               constant QkMRoPEBatchParams &p [[buffer(5)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint j [[thread_index_in_threadgroup]]) {
    uint h = tg.x, r = tg.y;
    if (r >= p.rows) return;
    uint kv_pos = p.pos + r;
    bool key = h >= p.heads;
    uint head = key ? h - p.heads : h, d = p.dim;
    uint ki = 2u * p.heads * d + head * d, vi = ki + p.kvHeads * d;
    device float *row_packed = packed + ulong(r) * p.inStride;
    device float *x = row_packed + (key ? ki : head * 2u * d);
    threadgroup float sums[8], tmp[256];
    float v = x[j];
    float inv = rsqrt(group_sum(v * v, j, d, sums) / float(d) + 1e-6f);
    tmp[j] = v * inv * (key ? kw[j] : qw[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = tmp[j];
    if (j < p.rotary) {
        uint half_dim = p.rotary / 2u, i = j % half_dim;
        uint axis_pos;
        if (i < p.secT) {
            axis_pos = mrope_pos[r];
        } else if (i < p.secT + p.secH) {
            axis_pos = mrope_pos[p.rows + r];
        } else {
            axis_pos = mrope_pos[2u * p.rows + r];
        }
        float angle = float(axis_pos) * pow(p.base, -float(2u * i) / float(p.rotary));
        float cs;
        float sn = sincos(angle, cs);
        v = j < half_dim ? v * cs - tmp[i + half_dim] * sn
                         : v * cs + tmp[i] * sn;
    }
    if (key) {
        ulong idx = (ulong(kv_pos) * p.kvHeads + head) * d + j;
        kv[idx] = half(v);
        kv[idx + ulong(p.capacity) * p.kvHeads * d] = half(row_packed[vi + j]);
    } else {
        x[j] = v;
    }
}

kernel void q35_attention(device const float *packed [[buffer(0)]], device const half *kv [[buffer(1)]],
                          device float *out [[buffer(2)]], constant Attention &p [[buffer(3)]],
                          uint h [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) {
    uint d = p.dim, kid = h/(p.heads/p.kvHeads);
    float q = packed[2*h*d+j], gate = packed[(2*h+1)*d+j];
    float high = -INFINITY, den = 0, acc = 0;
    threadgroup float sums[8];
    for (uint t=0; t<=p.pos; ++t) {
        uint idx = (t*p.kvHeads+kid)*d+j;
        float score = group_sum(q*float(kv[idx]),j,d,sums)*rsqrt(float(d));
        float next = max(high,score), prev = exp(high-next), w = exp(score-next);
        acc = acc*prev+w*float(kv[idx+p.capacity*p.kvHeads*d]);
        den = den*prev+w;
        high = next;
    }
    out[h*d+j] = (acc/den)/(1.f+exp(-gate));
}

kernel void q35_half_check(device const float *x [[buffer(0)]], device half *bits [[buffer(1)]],
                           device float *back [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i < p.x) {
        half value = half(x[i]);
        bits[i] = value;
        back[i] = float(value);
    }
}

// A SIMD group accumulates a contiguous tile of causal attention. The partial
// holds its normalized value vector and log partition function for the merge.
kernel void q35_attention_tile(device const float *packed [[buffer(0)]], device const half *kv [[buffer(1)]],
                               device float *partial [[buffer(2)]], constant Attention &p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint start = group.x * p.pad;
    if (start > p.pos) return;
    uint head = group.y, kid = head / (p.heads / p.kvHeads);
    uint stride = p.kvHeads * p.dim, slots = (p.capacity + p.pad - 1) / p.pad;
    device const float4 *q = (device const float4 *)(packed + 2 * head * p.dim);
    float4 qa = q[lane], qb = q[lane + 32], a = 0, b = 0;
    float high = -INFINITY, den = 0;
    for (uint t = start; t < min(start + p.pad, p.pos + 1); ++t) {
        device const half4 *k = (device const half4 *)(kv + t * stride + kid * p.dim);
        device const half4 *v = k + p.capacity * stride / 4;
        float score = simd_sum(dot(qa, float4(k[lane])) + dot(qb, float4(k[lane+32]))) * rsqrt(float(p.dim));
        float next = max(high, score), prev = exp(high - next), w = exp(score - next);
        a = a * prev + w * float4(v[lane]);
        b = b * prev + w * float4(v[lane + 32]);
        den = den * prev + w;
        high = next;
    }
    device float *row = partial + (head * slots + group.x) * (p.dim + 4);
    ((device float4 *)row)[lane] = a / den;
    ((device float4 *)row)[lane + 32] = b / den;
    if (lane == 0) row[p.dim] = high + log(den);
}

kernel void q35_attention_merge(device const float *packed [[buffer(0)]], device const float *partial [[buffer(1)]],
                                device float *out [[buffer(2)]], constant Attention &p [[buffer(3)]],
                                uint head [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]]) {
    uint slots = (p.capacity + p.pad - 1) / p.pad;
    device const float *row = partial + head * slots * (p.dim + 4);
    uint n_tiles = p.pos / p.pad;
    float val;
    if (n_tiles == 0u) {
        val = row[j];
    } else {
        float high = -INFINITY, den = 0, acc = 0;
        for (uint tile = 0; tile <= n_tiles; ++tile, row += p.dim + 4) {
            float score = row[p.dim], next = max(high, score);
            float prev = exp(high - next), w = exp(score - next);
            acc = acc * prev + w * row[j];
            den = den * prev + w;
            high = next;
        }
        val = acc / den;
    }
    float gate = packed[(2 * head + 1) * p.dim + j];
    out[head * p.dim + j] = val / (1.f + exp(-gate));
}

struct AttentionBatch {
    uint heads, kvHeads, dim, pos, rows, capacity, inStride, outStride, tile, rowBase, pad1, pad2;
};

// One 32-lane SIMD group processes 4 query rows for one head across one KV tile,
// reusing each KV half4 load across all 4 query rows with zero threadgroup barriers.
kernel void q35_attention_tile_batch(device const float *packed [[buffer(0)]], device const half *kv [[buffer(1)]],
                                     device float *partial [[buffer(2)]], constant AttentionBatch &p [[buffer(3)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint q_local = group.z * 4u;
    uint r0 = p.rowBase + q_local;
    if (r0 >= p.rows) return;
    uint start = group.x * p.tile;
    uint max_pos = p.pos + min(r0 + 3u, p.rows - 1u);
    if (start > max_pos) return;
    uint head = group.y, kid = head / (p.heads / p.kvHeads);
    uint stride = p.kvHeads * p.dim, slots = (p.capacity + p.tile - 1u) / p.tile;
    float inv_sqrt_d = rsqrt(float(p.dim));

    float4 qa[4], qb[4], va[4], vb[4];
    float high[4], den[4];
    for (uint q = 0; q < 4u; ++q) {
        uint r = min(r0 + q, p.rows - 1u);
        device const float4 *qptr = (device const float4 *)(packed + ulong(r) * p.inStride + 2u * head * p.dim);
        qa[q] = qptr[lane];
        qb[q] = qptr[lane + 32u];
        va[q] = 0.0f;
        vb[q] = 0.0f;
        high[q] = -INFINITY;
        den[q] = 0.0f;
    }

    uint end = min(start + p.tile, max_pos + 1u);
    ulong v_off4 = (ulong(p.capacity) * stride) / 4u;
    for (uint t = start; t < end; ++t) {
        device const half4 *k = (device const half4 *)(kv + ulong(t) * stride + kid * p.dim);
        device const half4 *v = k + v_off4;
        float4 ka = float4(k[lane]), kb = float4(k[lane + 32u]);
        float4 v0 = float4(v[lane]), v1 = float4(v[lane + 32u]);
        for (uint q = 0; q < 4u; ++q) {
            if (r0 + q < p.rows && t <= p.pos + r0 + q) {
                float score = simd_sum(dot(qa[q], ka) + dot(qb[q], kb)) * inv_sqrt_d;
                float next = max(high[q], score), prev = exp(high[q] - next), w = exp(score - next);
                va[q] = va[q] * prev + w * v0;
                vb[q] = vb[q] * prev + w * v1;
                den[q] = den[q] * prev + w;
                high[q] = next;
            }
        }
    }

    ulong partial_row_stride = ulong(p.heads) * slots * (p.dim + 4u);
    for (uint q = 0; q < 4u; ++q) {
        uint r = r0 + q;
        if (r < p.rows && p.pos + r >= start && den[q] > 0.0f) {
            device float *dst = partial + ulong(q_local + q) * partial_row_stride + ulong(head * slots + group.x) * (p.dim + 4u);
            ((device float4 *)dst)[lane] = va[q] / den[q];
            ((device float4 *)dst)[lane + 32u] = vb[q] / den[q];
            if (lane == 0u) dst[p.dim] = high[q] + log(den[q]);
        }
    }
}

kernel void q35_attention_merge_batch(device const float *packed [[buffer(0)]], device const float *partial [[buffer(1)]],
                                      device float *out [[buffer(2)]], constant AttentionBatch &p [[buffer(3)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint j [[thread_index_in_threadgroup]]) {
    uint head = tg.x, local_r = tg.y, r = p.rowBase + local_r;
    if (r >= p.rows) {
        if (p.pad1) reinterpret_cast<device half *>(out)[ulong(r) * p.outStride + head * p.dim + j] = half(0.0f);
        else out[ulong(r) * p.outStride + head * p.dim + j] = 0.0f;
        return;
    }
    uint pos = p.pos + r;
    uint slots = (p.capacity + p.tile - 1u) / p.tile;
    ulong partial_row_stride = ulong(p.heads) * slots * (p.dim + 4u);
    device const float *row = partial + ulong(local_r) * partial_row_stride + ulong(head * slots) * (p.dim + 4u);
    float high = -INFINITY, den = 0.0f, acc = 0.0f;
    for (uint tile = 0; tile <= pos / p.tile; ++tile, row += p.dim + 4u) {
        float score = row[p.dim], next = max(high, score);
        float prev = exp(high - next), w = exp(score - next);
        acc = acc * prev + w * row[j];
        den = den * prev + w;
        high = next;
    }
    float gate = packed[ulong(r) * p.inStride + (2u * head + 1u) * p.dim + j];
    float val = (acc / den) / (1.f + exp(-gate));
    if (p.pad1) reinterpret_cast<device half *>(out)[ulong(r) * p.outStride + head * p.dim + j] = half(val);
    else out[ulong(r) * p.outStride + head * p.dim + j] = val;
}

kernel void q35_rms_norm_f16(device const float *x [[buffer(0)]],
                             device const float *w [[buffer(1)]],
                             device half *y_f16 [[buffer(2)]],
                             device float *y_f32 [[buffer(3)]],
                             constant uint4 &p [[buffer(4)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    uint hidden = p.x;
    device const float *xr = x + ulong(tg) * hidden;
    device half *yh = y_f16 + ulong(tg) * hidden;
    float s = 0.0f;
    for (uint i = tid; i < hidden; i += 256u) {
        float v = xr[i];
        s += v * v;
    }
    s = simd_sum(s);
    threadgroup float sgSum[8];
    if (lane == 0u) sgSum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = tid < 8u ? sgSum[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0u) sgSum[0] = rsqrt(total / float(hidden) + as_type<float>(p.z));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sgSum[0];
    if (p.y) {
        device float *yf = y_f32 + ulong(tg) * hidden;
        for (uint i = tid; i < hidden; i += 256u) {
            float val = xr[i] * inv * w[i];
            yh[i] = half(val);
            yf[i] = val;
        }
    } else {
        for (uint i = tid; i < hidden; i += 256u) {
            yh[i] = half(xr[i] * inv * w[i]);
        }
    }
}

kernel void q35_silu_mul_f16(device const float *a [[buffer(0)]],
                             device const float *b [[buffer(1)]],
                             device half *out_f16 [[buffer(2)]],
                             constant uint4 &p [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id < p.x) {
        float v = a[id];
        out_f16[id] = half((v / (1.0f + exp(-v))) * b[id]);
    }
}

// ===========================================================================
// Shared-Weight Multi-Token Speculative Verification + Per-Step Checkpointing
// ===========================================================================
struct VerifyGemvParams {
    uint rows, cols, rowBytes, tokens, xStride, yStride, addResidual, pad;
};

struct ConvVerifyParams {
    uint convDim, kernelSz, rows, inStride, ckptStride, pad0, pad1, pad2;
};

struct DeltaVerifyParams {
    uint kh, vh, d, rows, inStride, outStride, ckptStride, pad1;
};

#define DECLARE_VERIFY_ACC() \
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f, \
          acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f

#define ACCUM_VERIFY_2(W0, W1, IDX0, IDX1) \
    do { \
        acc0 += dot((W0), x4[(IDX0)]) + dot((W1), x4[(IDX1)]); \
        if (n_tok > 1u) { \
            ulong b1_ = ulong(x_stride4); \
            acc1 += dot((W0), x4[b1_ + (IDX0)]) + dot((W1), x4[b1_ + (IDX1)]); \
            if (n_tok > 2u) { \
                ulong b2_ = 2ul * b1_; \
                acc2 += dot((W0), x4[b2_ + (IDX0)]) + dot((W1), x4[b2_ + (IDX1)]); \
                if (n_tok > 3u) { \
                    ulong b3_ = 3ul * b1_; \
                    acc3 += dot((W0), x4[b3_ + (IDX0)]) + dot((W1), x4[b3_ + (IDX1)]); \
                    if (n_tok > 4u) { \
                        ulong b4_ = 4ul * b1_; \
                        acc4 += dot((W0), x4[b4_ + (IDX0)]) + dot((W1), x4[b4_ + (IDX1)]); \
                        if (n_tok > 5u) { \
                            ulong b5_ = 5ul * b1_; \
                            acc5 += dot((W0), x4[b5_ + (IDX0)]) + dot((W1), x4[b5_ + (IDX1)]); \
                            if (n_tok > 6u) { \
                                ulong b6_ = 6ul * b1_; \
                                acc6 += dot((W0), x4[b6_ + (IDX0)]) + dot((W1), x4[b6_ + (IDX1)]); \
                                if (n_tok > 7u) { \
                                    ulong b7_ = 7ul * b1_; \
                                    acc7 += dot((W0), x4[b7_ + (IDX0)]) + dot((W1), x4[b7_ + (IDX1)]); \
                                } \
                            } \
                        } \
                    } \
                } \
            } \
        } \
    } while (0)

#define ACCUM_VERIFY_1(WV, IDX) \
    do { \
        acc0 += dot((WV), x4[(IDX)]); \
        if (n_tok > 1u) { \
            ulong b1_ = ulong(x_stride4); \
            acc1 += dot((WV), x4[b1_ + (IDX)]); \
            if (n_tok > 2u) { \
                acc2 += dot((WV), x4[2ul * b1_ + (IDX)]); \
                if (n_tok > 3u) { \
                    acc3 += dot((WV), x4[3ul * b1_ + (IDX)]); \
                    if (n_tok > 4u) { \
                        acc4 += dot((WV), x4[4ul * b1_ + (IDX)]); \
                        if (n_tok > 5u) { \
                            acc5 += dot((WV), x4[5ul * b1_ + (IDX)]); \
                            if (n_tok > 6u) { \
                                acc6 += dot((WV), x4[6ul * b1_ + (IDX)]); \
                                if (n_tok > 7u) { \
                                    acc7 += dot((WV), x4[7ul * b1_ + (IDX)]); \
                                } \
                            } \
                        } \
                    } \
                } \
            } \
        } \
    } while (0)

#define WRITE_VERIFY_TOK(TOK_IDX, ACC_VAR) \
    do { \
        if (n_tok > (TOK_IDX)) { \
            float tot_ = simd_sum(ACC_VAR); \
            if (lane == 0u) { \
                ulong out_idx_ = ulong(TOK_IDX) * p.yStride + row; \
                if (p.addResidual) y[out_idx_] += tot_; \
                else y[out_idx_] = tot_; \
            } \
        } \
    } while (0)

#define FLUSH_VERIFY_ACC() \
    do { \
        WRITE_VERIFY_TOK(0u, acc0); \
        WRITE_VERIFY_TOK(1u, acc1); \
        WRITE_VERIFY_TOK(2u, acc2); \
        WRITE_VERIFY_TOK(3u, acc3); \
        WRITE_VERIFY_TOK(4u, acc4); \
        WRITE_VERIFY_TOK(5u, acc5); \
        WRITE_VERIFY_TOK(6u, acc6); \
        WRITE_VERIFY_TOK(7u, acc7); \
    } while (0)

kernel void q35_verify_q4k(device const uchar *W [[buffer(0)]],
                           device const float4 *x4 [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant VerifyGemvParams &p [[buffer(3)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4u * group + simd;
    if (row >= p.rows) return;
    uint n_tok = min(p.tokens, 8u);
    uint k_blocks = p.cols / 256u;
    uint lane8 = lane & 7u;
    uint x_stride4 = p.xStride / 4u;
    DECLARE_VERIFY_ACC();
    device const uchar *wr = W + ulong(row) * p.rowBytes;

    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        device const uchar *b = wr + k * 144u;
        device const half *d = reinterpret_cast<device const half *>(b);
        float d0 = float(d[0]), d1 = float(d[1]);
        device const uchar *s = b + 4;
        #pragma clang loop unroll(full)
        for (uint pr = 0; pr < 4u; ++pr) {
            uint j0 = 2u * pr, j1 = j0 + 1u;
            uint sc0 = j0 < 4u ? (s[j0] & 63u) : ((s[j0 + 4u] & 15u) | ((s[j0 - 4u] >> 6u) << 4u));
            uint mn0 = j0 < 4u ? (s[j0 + 4u] & 63u) : ((s[j0 + 4u] >> 4u) | ((s[j0] >> 6u) << 4u));
            uint sc1 = j1 < 4u ? (s[j1] & 63u) : ((s[j1 + 4u] & 15u) | ((s[j1 - 4u] >> 6u) << 4u));
            uint mn1 = j1 < 4u ? (s[j1 + 4u] & 63u) : ((s[j1 + 4u] >> 4u) | ((s[j1] >> 6u) << 4u));
            uchar4 pk = *reinterpret_cast<device const packed_uchar4 *>(b + 16u + 32u * pr + 4u * lane8);
            float4 w0 = (d0 * float(sc0)) * float4(pk & 15u) - float4(d1 * float(mn0));
            float4 w1 = (d0 * float(sc1)) * float4(pk >> 4u) - float4(d1 * float(mn1));
            uint idx0 = 64u * k + 8u * j0 + lane8;
            uint idx1 = 64u * k + 8u * j1 + lane8;
            ACCUM_VERIFY_2(w0, w1, idx0, idx1);
        }
    }
    FLUSH_VERIFY_ACC();
}

kernel void q35_verify_q5k(device const uchar *W [[buffer(0)]],
                           device const float4 *x4 [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant VerifyGemvParams &p [[buffer(3)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4u * group + simd;
    if (row >= p.rows) return;
    uint n_tok = min(p.tokens, 8u);
    uint k_blocks = p.cols / 256u;
    uint lane8 = lane & 7u;
    uint x_stride4 = p.xStride / 4u;
    DECLARE_VERIFY_ACC();
    device const uchar *wr = W + ulong(row) * p.rowBytes;

    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        device const uchar *b = wr + k * 176u;
        device const half *d = reinterpret_cast<device const half *>(b);
        float d0 = float(d[0]), d1 = float(d[1]);
        device const uchar *s = b + 4;
        uchar4 high = *reinterpret_cast<device const packed_uchar4 *>(b + 16u + 4u * lane8);
        #pragma clang loop unroll(full)
        for (uint pr = 0; pr < 4u; ++pr) {
            uint j0 = 2u * pr, j1 = j0 + 1u;
            uint sc0 = j0 < 4u ? (s[j0] & 63u) : ((s[j0 + 4u] & 15u) | ((s[j0 - 4u] >> 6u) << 4u));
            uint mn0 = j0 < 4u ? (s[j0 + 4u] & 63u) : ((s[j0 + 4u] >> 4u) | ((s[j0] >> 6u) << 4u));
            uint sc1 = j1 < 4u ? (s[j1] & 63u) : ((s[j1 + 4u] & 15u) | ((s[j1 - 4u] >> 6u) << 4u));
            uint mn1 = j1 < 4u ? (s[j1 + 4u] & 63u) : ((s[j1 + 4u] >> 4u) | ((s[j1] >> 6u) << 4u));
            uchar4 pk = *reinterpret_cast<device const packed_uchar4 *>(b + 48u + 32u * pr + 4u * lane8);
            uchar4 q0 = (pk & 15u) | (((high >> j0) & 1u) << 4u);
            uchar4 q1 = (pk >> 4u) | (((high >> j1) & 1u) << 4u);
            float4 w0 = (d0 * float(sc0)) * float4(q0) - float4(d1 * float(mn0));
            float4 w1 = (d0 * float(sc1)) * float4(q1) - float4(d1 * float(mn1));
            uint idx0 = 64u * k + 8u * j0 + lane8;
            uint idx1 = 64u * k + 8u * j1 + lane8;
            ACCUM_VERIFY_2(w0, w1, idx0, idx1);
        }
    }
    FLUSH_VERIFY_ACC();
}

kernel void q35_verify_q6k(device const uchar *W [[buffer(0)]],
                           device const float4 *x4 [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant VerifyGemvParams &p [[buffer(3)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4u * group + simd;
    if (row >= p.rows) return;
    uint n_tok = min(p.tokens, 8u);
    uint k_blocks = p.cols / 256u;
    uint lane8 = lane & 7u;
    uint x_stride4 = p.xStride / 4u;
    DECLARE_VERIFY_ACC();
    device const uchar *wr = W + ulong(row) * p.rowBytes;

    for (uint k = lane >> 3; k < k_blocks; k += 4u) {
        device const uchar *b = wr + k * 210u;
        float scale = float(*reinterpret_cast<device const half *>(b + 208));
        device const char *s = reinterpret_cast<device const char *>(b + 192);
        #pragma clang loop unroll(full)
        for (uint h = 0; h < 2u; ++h) {
            uchar4 hi = *reinterpret_cast<device const packed_uchar4 *>(b + 128u + 32u * h + 4u * lane8);
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 2u; ++c) {
                uchar4 lo = *reinterpret_cast<device const packed_uchar4 *>(b + 64u * h + 32u * c + 4u * lane8);
                float4 a = float4((lo & 15u) | (((hi >> (2u * c)) & 3u) << 4u)) - 32.0f;
                float4 z = float4((lo >> 4u) | (((hi >> (2u * c + 4u)) & 3u) << 4u)) - 32.0f;
                uint g = 8u * h + 2u * c + (lane8 >> 2u);
                float4 wa = (scale * float(s[g])) * a;
                float4 wz = (scale * float(s[g + 4u])) * z;
                uint idx0 = 64u * k + 32u * h + 8u * c + lane8;
                uint idx1 = idx0 + 16u;
                ACCUM_VERIFY_2(wa, wz, idx0, idx1);
            }
        }
    }
    FLUSH_VERIFY_ACC();
}

kernel void q35_verify_q8_0(device const uchar *W [[buffer(0)]],
                            device const float4 *x4 [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant VerifyGemvParams &p [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint row = 4u * group + simd;
    if (row >= p.rows) return;
    uint n_tok = min(p.tokens, 8u);
    uint blocks = p.cols / 32u;
    uint x_stride4 = p.xStride / 4u;
    DECLARE_VERIFY_ACC();
    device const uchar *wr = W + ulong(row) * p.rowBytes;

    for (uint k = lane; k < blocks; k += 32u) {
        device const uchar *b = wr + k * 34u;
        float scale = float(*reinterpret_cast<device const half *>(b));
        device const char *q = reinterpret_cast<device const char *>(b + 2);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8u; ++i) {
            float4 wv = scale * float4(*reinterpret_cast<device const packed_char4 *>(q + 4u * i));
            uint idx = 8u * k + i;
            ACCUM_VERIFY_1(wv, idx);
        }
    }
    FLUSH_VERIFY_ACC();
}

kernel void q35_conv_verify(device float *packed [[buffer(0)]],
                            device float *state [[buffer(1)]],
                            device const float *weights [[buffer(2)]],
                            device float *ckpt [[buffer(3)]],
                            constant ConvVerifyParams &p [[buffer(4)]],
                            uint c [[thread_position_in_grid]]) {
    if (c >= p.convDim) return;
    float s0 = state[c], s1 = state[p.convDim + c], s2 = state[2u * p.convDim + c];
    device const float *w = weights + c * 4u;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint r = 0; r < p.rows; ++r) {
        device float *row_p = packed + ulong(r) * p.inStride;
        float x = row_p[c];
        float sum = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        row_p[c] = sum / (1.0f + exp(-sum));
        if (r + 1u < p.rows) {
            device float *dst = ckpt + ulong(r) * p.ckptStride;
            dst[c] = s0;
            dst[p.convDim + c] = s1;
            dst[2u * p.convDim + c] = s2;
        }
    }
    state[c] = s0;
    state[p.convDim + c] = s1;
    state[2u * p.convDim + c] = s2;
}

kernel void q35_delta_verify(device const float *packed [[buffer(0)]],
                             device float *state [[buffer(1)]],
                             device const float *a [[buffer(2)]],
                             device const float *dt [[buffer(3)]],
                             device const float *norm [[buffer(4)]],
                             device float *out [[buffer(5)]],
                             device float *ckpt [[buffer(6)]],
                             constant DeltaVerifyParams &p [[buffer(7)]],
                             uint h [[threadgroup_position_in_grid]],
                             uint j [[thread_index_in_threadgroup]]) {
    uint kh = p.kh, vh = p.vh, d = 128u, krow = (h % kh) * d;
    uint conv = (2u * kh + vh) * d, val = vh * d;
    float a_h = a[h], dt_h = dt[h], norm_j = norm[j];
    ulong head_off = ulong(h) * d * d + j;
    device float *s = state + head_off;
    float s_col[128];
    for (uint i = 0; i < 128u; ++i) s_col[i] = s[i * 128u];
    threadgroup float sums[8], qs[128], ks[128];
    for (uint r = 0; r < p.rows; ++r) {
        device const float *prow = packed + ulong(r) * p.inStride;
        device float *orow = out + ulong(r) * p.outStride;
        float q = prow[krow + j], k = prow[kh * d + krow + j];
        qs[j] = q * rsqrt(group_sum(q * q, j, d, sums) + 1e-6f) * rsqrt(float(d));
        ks[j] = k * rsqrt(group_sum(k * k, j, d, sums) + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = prow[conv + val + h] + dt_h;
        float decay = exp(a_h * (max(alpha, 0.f) + log(1.f + exp(-abs(alpha)))));
        float beta = 1.f / (1.f + exp(-prow[conv + val + vh + h]));
        float dot_k = 0.0f;
        for (uint i = 0; i < 128u; ++i) dot_k += s_col[i] * ks[i];
        float update = beta * (prow[2u * kh * d + h * d + j] - decay * dot_k);
        float y = 0.0f;
        for (uint i = 0; i < 128u; ++i) {
            float v = decay * s_col[i] + ks[i] * update;
            s_col[i] = v;
            y += v * qs[i];
        }
        float inv = rsqrt(group_sum(y * y, j, d, sums) / float(d) + 1e-6f);
        float z = prow[conv + h * d + j];
        orow[h * d + j] = y * inv * norm_j * (z / (1.f + exp(-z)));
        if (r + 1u < p.rows) {
            device float *cdst = ckpt + ulong(r) * p.ckptStride + head_off;
            for (uint i = 0; i < 128u; ++i) cdst[i * 128u] = s_col[i];
        }
    }
    for (uint i = 0; i < 128u; ++i) s[i * 128u] = s_col[i];
}
