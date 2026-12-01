// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
    uint size3;
    uint size4;
};

typedef uint type_1[1];
typedef float type_3[1];
struct type_5 {
    metal::float2 inner[128];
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
, device type_1 const& keys [[buffer(0)]]
, device type_1 const& values [[buffer(1)]]
, device type_3 const& input [[buffer(2)]]
, device type_3& keyOut [[buffer(3)]]
, device type_3& valueOut [[buffer(4)]]
, threadgroup type_5& partial
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(__local_invocation_id == metal::uint3(0u))) {
        partial = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float2 acc = metal::float2(0.0);
    uint pair = 0u;
    uint step = 32u;
    uint lane = tid & 63u;
    uint row = (group.x * 2u) + naga_div(tid, 64u);
    uint blockByte = naga_div(lane, 32u) * 18u;
    uint dataByte = (blockByte + 2u) + (lane & 15u);
    uint shift = ((dataByte & 3u) * 8u) + (naga_div(lane & 31u, 16u) * 4u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e95 = pair;
            pair = _e95 + 1u;
        }
        loop_init = false;
        uint _e35 = pair;
        if (_e35 < 64u) {
        } else {
            break;
        }
        {
            uint _e40 = pair;
            uint base = (row * 576u) + (_e40 * 9u);
            uint scaleWord = base + naga_div(blockByte, 4u);
            uint scaleShift = (blockByte & 3u) * 8u;
            uint _e53 = keys[metal::min(unsigned(scaleWord), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint _e59 = values[metal::min(unsigned(scaleWord), (_buffer_sizes.size1 - 0 - 4) / 4)];
            metal::float2 scale = metal::float2(float2(as_type<half2>((_e53 >> scaleShift))).x, float2(as_type<half2>((_e59 >> scaleShift))).x);
            uint word = base + naga_div(dataByte, 4u);
            uint _e69 = keys[metal::min(unsigned(word), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint _e72 = values[metal::min(unsigned(word), (_buffer_sizes.size1 - 0 - 4) / 4)];
            metal::uint2 packed = metal::uint2(_e69, _e72);
            metal::uint2 nibble = (packed >> metal::uint2(shift)) & metal::uint2(15u);
            metal::float2 _e79 = acc;
            uint _e86 = pair;
            float _e91 = input[metal::min(unsigned((_e86 * 64u) + lane), (_buffer_sizes.size2 - 0 - 4) / 4)];
            acc = _e79 + ((scale * (static_cast<metal::float2>(nibble) - metal::float2(8.0))) * _e91);
        }
    }
    metal::float2 _e99 = acc;
    partial.inner[tid] = _e99;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e116 = step;
            step = _e116 >> 1u;
        }
        loop_init_1 = false;
        uint _e102 = step;
        if (_e102 > 0u) {
        } else {
            break;
        }
        {
            uint _e105 = step;
            if (lane < _e105) {
                metal::float2 _e109 = partial.inner[tid];
                uint _e111 = step;
                metal::float2 _e114 = partial.inner[tid + _e111];
                partial.inner[tid] = _e109 + _e114;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (lane == 0u) {
        float _e126 = partial.inner[tid].x;
        keyOut[metal::min(unsigned(row), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e126;
        float _e132 = partial.inner[tid].y;
        valueOut[metal::min(unsigned(row), (_buffer_sizes.size4 - 0 - 4) / 4)] = _e132;
        return;
    } else {
        return;
    }
}
