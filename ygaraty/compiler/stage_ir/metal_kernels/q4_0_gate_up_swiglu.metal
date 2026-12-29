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
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 group [[threadgroup_position_in_grid]]
, uint tid [[thread_index_in_threadgroup]]
, metal::uint3 __local_invocation_id [[thread_position_in_threadgroup]]
, device type_1 const& gate [[buffer(0)]]
, device type_1 const& up [[buffer(1)]]
, device type_3 const& x [[buffer(2)]]
, device type_3& gateOut [[buffer(3)]]
, device type_3& hidden [[buffer(4)]]
, threadgroup type_5& partial
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(__local_invocation_id == metal::uint3(0u))) {
        partial = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float2 acc = metal::float2(0.0);
    uint b = {};
    uint step = 16u;
    uint lane = naga_mod(tid, 32u);
    uint row = (group.x * 4u) + naga_div(tid, 32u);
    uint j = naga_mod(lane, 16u);
    b = naga_div(lane, 16u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e108 = b;
            b = _e108 + 2u;
        }
        loop_init = false;
        uint _e18 = b;
        if (_e18 < 128u) {
        } else {
            break;
        }
        {
            uint _e23 = b;
            uint base = ((row * 128u) + _e23) * 18u;
            uint shift = (base & 2u) * 8u;
            uint _e35 = gate[metal::min(unsigned(naga_div(base, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint _e43 = up[metal::min(unsigned(naga_div(base, 4u)), (_buffer_sizes.size1 - 0 - 4) / 4)];
            metal::float2 scale = metal::float2(float2(as_type<half2>((_e35 >> shift))).x, float2(as_type<half2>((_e43 >> shift))).x);
            uint byte = (base + 2u) + j;
            uint _e55 = gate[metal::min(unsigned(naga_div(byte, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint _e60 = up[metal::min(unsigned(naga_div(byte, 4u)), (_buffer_sizes.size1 - 0 - 4) / 4)];
            metal::uint2 q = metal::uint2(_e55, _e60) >> metal::uint2(naga_mod(byte, 4u) * 8u);
            metal::float2 lo = (static_cast<metal::float2>(q & metal::uint2(15u)) - metal::float2(8.0)) * scale;
            metal::float2 hi = (static_cast<metal::float2>((q >> metal::uint2(4u)) & metal::uint2(15u)) - metal::float2(8.0)) * scale;
            metal::float2 _e87 = acc;
            uint _e89 = b;
            float _e94 = x[metal::min(unsigned((_e89 * 32u) + j), (_buffer_sizes.size2 - 0 - 4) / 4)];
            uint _e97 = b;
            float _e104 = x[metal::min(unsigned(((_e97 * 32u) + j) + 16u), (_buffer_sizes.size2 - 0 - 4) / 4)];
            acc = _e87 + ((lo * _e94) + (hi * _e104));
        }
    }
    metal::float2 _e113 = acc;
    partial.inner[tid] = _e113;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e130 = step;
            step = _e130 >> 1u;
        }
        loop_init_1 = false;
        uint _e116 = step;
        if (_e116 > 0u) {
        } else {
            break;
        }
        {
            uint _e119 = step;
            if (lane < _e119) {
                metal::float2 _e123 = partial.inner[tid];
                uint _e125 = step;
                metal::float2 _e128 = partial.inner[tid + _e125];
                partial.inner[tid] = _e123 + _e128;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (lane == 0u) {
        metal::float2 gu = partial.inner[tid];
        gateOut[metal::min(unsigned(row), (_buffer_sizes.size3 - 0 - 4) / 4)] = gu.x;
        hidden[metal::min(unsigned(row), (_buffer_sizes.size4 - 0 - 4) / 4)] = (gu.x / (1.0 + metal::exp(-(gu.x)))) * gu.y;
        return;
    } else {
        return;
    }
}
