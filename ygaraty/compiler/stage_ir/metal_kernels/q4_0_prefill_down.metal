// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
};

typedef uint type_1[1];
typedef float type_3[1];
struct type_6 {
    metal::float4 inner[128];
};
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 group [[threadgroup_position_in_grid]]
, uint tid [[thread_index_in_threadgroup]]
, metal::uint3 __local_invocation_id [[thread_position_in_threadgroup]]
, device type_1 const& weights [[buffer(0)]]
, device type_3 const& x [[buffer(1)]]
, device type_3& residual [[buffer(2)]]
, constant metal::uint4& shape [[buffer(3)]]
, threadgroup type_6& partial
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(__local_invocation_id == metal::uint3(0u))) {
        partial = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 acc = metal::float4(0.0);
    uint pair = 0u;
    uint step = 32u;
    bool local = {};
    uint lane = tid & 63u;
    uint row = (group.x * 2u) + naga_div(tid, 64u);
    uint token = group.y * 4u;
    uint _e22 = shape.x;
    metal::uint4 offsets = metal::min(metal::uint4(token) + metal::uint4(0u, 1u, 2u, 3u), metal::uint4(_e22 - 1u)) * 12288u;
    uint blockByte = naga_div(lane, 32u) * 18u;
    uint dataByte = (blockByte + 2u) + (lane & 15u);
    uint shift = ((dataByte & 3u) * 8u) + (naga_div(lane & 31u, 16u) * 4u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e118 = pair;
            pair = _e118 + 1u;
        }
        loop_init = false;
        uint _e54 = pair;
        if (_e54 < 192u) {
        } else {
            break;
        }
        {
            uint _e59 = pair;
            uint base = (row * 1728u) + (_e59 * 9u);
            uint _e68 = weights[metal::min(unsigned(base + naga_div(blockByte, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            float scale = float2(as_type<half2>((_e68 >> ((blockByte & 3u) * 8u)))).x;
            uint _e81 = weights[metal::min(unsigned(base + naga_div(dataByte, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint nibble = (_e81 >> shift) & 15u;
            float weight = scale * (static_cast<float>(nibble) - 8.0);
            uint _e89 = pair;
            uint col = (_e89 * 64u) + lane;
            metal::float4 _e93 = acc;
            float _e98 = x[metal::min(unsigned(offsets.x + col), (_buffer_sizes.size1 - 0 - 4) / 4)];
            float _e103 = x[metal::min(unsigned(offsets.y + col), (_buffer_sizes.size1 - 0 - 4) / 4)];
            float _e108 = x[metal::min(unsigned(offsets.z + col), (_buffer_sizes.size1 - 0 - 4) / 4)];
            float _e113 = x[metal::min(unsigned(offsets.w + col), (_buffer_sizes.size1 - 0 - 4) / 4)];
            acc = _e93 + (weight * metal::float4(_e98, _e103, _e108, _e113));
        }
    }
    metal::float4 _e122 = acc;
    partial.inner[tid] = _e122;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e139 = step;
            step = _e139 >> 1u;
        }
        loop_init_1 = false;
        uint _e125 = step;
        if (_e125 > 0u) {
        } else {
            break;
        }
        {
            uint _e128 = step;
            if (lane < _e128) {
                metal::float4 _e132 = partial.inner[tid];
                uint _e134 = step;
                metal::float4 _e137 = partial.inner[tid + _e134];
                partial.inner[tid] = _e132 + _e137;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (lane < 4u) {
        uint _e149 = shape.x;
        local = (token + lane) < _e149;
    } else {
        local = false;
    }
    bool _e152 = local;
    if (_e152) {
        float _e159 = residual[metal::min(unsigned(((token + lane) * 4096u) + row), (_buffer_sizes.size2 - 0 - 4) / 4)];
        float _e164 = partial.inner[tid - lane][lane];
        residual[metal::min(unsigned(((token + lane) * 4096u) + row), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e159 + _e164;
        return;
    } else {
        return;
    }
}
