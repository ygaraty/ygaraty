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
, device type_1 const& weight [[buffer(0)]]
, device type_3 const& hidden [[buffer(1)]]
, device type_3& residual [[buffer(2)]]
, threadgroup type_4& partial
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(__local_invocation_id == metal::uint3(0u))) {
        partial = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float acc = 0.0;
    uint b = {};
    uint step = 64u;
    uint row = group.x;
    uint j = naga_mod(tid, 16u);
    b = naga_div(tid, 16u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e79 = b;
            b = _e79 + 8u;
        }
        loop_init = false;
        uint _e10 = b;
        if (_e10 < 384u) {
        } else {
            break;
        }
        {
            uint _e15 = b;
            uint base = ((row * 384u) + _e15) * 18u;
            uint _e23 = weight[metal::min(unsigned(naga_div(base, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            float scale = float2(as_type<half2>((_e23 >> ((base & 2u) * 8u)))).x;
            uint byte = (base + 2u) + j;
            uint _e38 = weight[metal::min(unsigned(naga_div(byte, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint q = _e38 >> ((byte & 3u) * 8u);
            float lo = (static_cast<float>(q & 15u) - 8.0) * scale;
            float hi = (static_cast<float>((q >> 4u) & 15u) - 8.0) * scale;
            float _e58 = acc;
            uint _e60 = b;
            float _e65 = hidden[metal::min(unsigned((_e60 * 32u) + j), (_buffer_sizes.size1 - 0 - 4) / 4)];
            uint _e68 = b;
            float _e75 = hidden[metal::min(unsigned(((_e68 * 32u) + j) + 16u), (_buffer_sizes.size1 - 0 - 4) / 4)];
            acc = _e58 + ((lo * _e65) + (hi * _e75));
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
            if (tid < _e90) {
                float _e94 = partial.inner[tid];
                uint _e96 = step;
                float _e99 = partial.inner[tid + _e96];
                partial.inner[tid] = _e94 + _e99;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        float _e108 = residual[metal::min(unsigned(row), (_buffer_sizes.size2 - 0 - 4) / 4)];
        float _e111 = partial.inner[0];
        residual[metal::min(unsigned(row), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e108 + _e111;
        return;
    } else {
        return;
    }
}
