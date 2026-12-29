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
struct type_4 {
    float inner[128];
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
, device type_3 const& input [[buffer(1)]]
, device type_3& output [[buffer(2)]]
, threadgroup type_4& partial
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(__local_invocation_id == metal::uint3(0u))) {
        partial = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float acc = 0.0;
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
            uint _e80 = pair;
            pair = _e80 + 1u;
        }
        loop_init = false;
        uint _e34 = pair;
        if (_e34 < 64u) {
        } else {
            break;
        }
        {
            uint _e39 = pair;
            uint base = (row * 576u) + (_e39 * 9u);
            uint _e48 = weights[metal::min(unsigned(base + naga_div(blockByte, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            float scale = float2(as_type<half2>((_e48 >> ((blockByte & 3u) * 8u)))).x;
            uint _e61 = weights[metal::min(unsigned(base + naga_div(dataByte, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint nibble = (_e61 >> shift) & 15u;
            float _e65 = acc;
            uint _e71 = pair;
            float _e76 = input[metal::min(unsigned((_e71 * 64u) + lane), (_buffer_sizes.size1 - 0 - 4) / 4)];
            acc = _e65 + ((scale * (static_cast<float>(nibble) - 8.0)) * _e76);
        }
    }
    float _e84 = acc;
    partial.inner[tid] = _e84;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e101 = step;
            step = _e101 >> 1u;
        }
        loop_init_1 = false;
        uint _e87 = step;
        if (_e87 > 0u) {
        } else {
            break;
        }
        {
            uint _e90 = step;
            if (lane < _e90) {
                float _e94 = partial.inner[tid];
                uint _e96 = step;
                float _e99 = partial.inner[tid + _e96];
                partial.inner[tid] = _e94 + _e99;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (lane == 0u) {
        float _e108 = output[metal::min(unsigned(row), (_buffer_sizes.size2 - 0 - 4) / 4)];
        float _e111 = partial.inner[tid];
        output[metal::min(unsigned(row), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e108 + _e111;
        return;
    } else {
        return;
    }
}
