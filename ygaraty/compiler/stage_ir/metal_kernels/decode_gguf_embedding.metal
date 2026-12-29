#include <metal_stdlib>
using namespace metal;

// GGML block_q6_K, 256 weights in 210 bytes. Each lane unpacks one (row, column).
kernel void embed_q6k(
    device const uint *token [[buffer(0)]],
    device const uchar *table [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x, row = gid.y;
    if (col >= dims.x) return;
    uint out_stride = dims.z ? dims.z : dims.x;
    if (dims.w != 0u && row >= dims.w) {
        output[ulong(row) * out_stride + col] = 0.0f;
        return;
    }
    device const uchar *b = table + ulong(token[row]) * dims.y + (col / 256u) * 210u;
    uint i = col % 256u;
    uint half_block = i / 128u, quadrant = (i / 32u) % 4u, lane = i % 32u;
    uchar lo = b[half_block * 64u + (quadrant % 2u) * 32u + lane];
    uchar hi = b[128u + half_block * 32u + lane];
    int q = int(((lo >> (4u * (quadrant / 2u))) & 15u) |
                (((hi >> (2u * quadrant)) & 3u) << 4u)) - 32;
    device const char *scales = reinterpret_cast<device const char *>(b + 192);
    half d = *reinterpret_cast<device const half *>(b + 208);
    output[ulong(row) * out_stride + col] = float(d) * float(scales[i / 16u]) * float(q);
}

// GGML block_q4_K has eight groups of 32 values sharing six-bit scales and minima.
kernel void embed_q4k(
    device const uint *token [[buffer(0)]],
    device const uchar *table [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x, row = gid.y;
    if (col >= dims.x) return;
    uint out_stride = dims.z ? dims.z : dims.x;
    if (dims.w != 0u && row >= dims.w) {
        output[ulong(row) * out_stride + col] = 0.0f;
        return;
    }
    device const uchar *b = table + ulong(token[row])*dims.y + (col/256u)*144u;
    device const uchar *s = b + 4;
    uint group = (col/32u)%8u;
    uint scale = group < 4 ? (s[group]&63u) : ((s[group+4]&15u) | ((s[group-4]>>6)<<4));
    uint minimum = group < 4 ? (s[group+4]&63u) : ((s[group+4]>>4) | ((s[group]>>6)<<4));
    uint q = (b[16+(group/2)*32+col%32] >> (4*(group%2))) & 15u;
    device const half *d = reinterpret_cast<device const half *>(b);
    output[ulong(row)*out_stride + col] = float(d[0])*float(scale*q) - float(d[1])*float(minimum);
}
