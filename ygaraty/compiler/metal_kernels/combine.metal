// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
    uint size3;
};

struct P {
    uint tokens;
    uint splits;
    uint p0_;
    uint p1_;
};
typedef float type_2[1];
typedef metal::float2 type_4[1];
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 wg [[threadgroup_position_in_grid]]
, metal::uint3 li [[thread_position_in_threadgroup]]
, device type_2 const& part [[buffer(0)]]
, device type_4 const& ml [[buffer(1)]]
, device type_2 const& qg [[buffer(2)]]
, device type_2& out [[buffer(3)]]
, constant P& p [[buffer(4)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    float mm = -300000000000000000000000000000000000000.0;
    uint s = 0u;
    float l = 0.0;
    float o = 0.0;
    uint s_1 = 0u;
    uint t = naga_div(wg.x, 16u);
    uint h = naga_mod(wg.x, 16u);
    uint d = li.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e34 = s;
            s = _e34 + 1u;
        }
        loop_init = false;
        uint _e13 = s;
        uint _e16 = p.splits;
        if (_e13 < _e16) {
        } else {
            break;
        }
        {
            float _e18 = mm;
            uint _e22 = p.splits;
            uint _e24 = s;
            float _e31 = ml[metal::min(unsigned((((t * _e22) + _e24) * 16u) + h), (_buffer_sizes.size1 - 0 - 8) / 8)].x;
            mm = metal::max(_e18, _e31);
        }
    }
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e80 = s_1;
            s_1 = _e80 + 1u;
        }
        loop_init_1 = false;
        uint _e42 = s_1;
        uint _e45 = p.splits;
        if (_e42 < _e45) {
        } else {
            break;
        }
        {
            uint _e49 = p.splits;
            uint _e51 = s_1;
            uint i = (((t * _e49) + _e51) * 16u) + h;
            float _e59 = ml[metal::min(unsigned(i), (_buffer_sizes.size1 - 0 - 8) / 8)].x;
            float _e60 = mm;
            float f = metal::exp(_e59 - _e60);
            float _e63 = l;
            float _e67 = ml[metal::min(unsigned(i), (_buffer_sizes.size1 - 0 - 8) / 8)].y;
            l = _e63 + (_e67 * f);
            float _e70 = o;
            float _e76 = part[metal::min(unsigned((i * 256u) + d), (_buffer_sizes.size0 - 0 - 4) / 4)];
            o = _e70 + (_e76 * f);
        }
    }
    float gate = qg[metal::min(unsigned((((t * 8192u) + (h * 512u)) + 256u) + d), (_buffer_sizes.size2 - 0 - 4) / 4)];
    float _e101 = o;
    float _e102 = l;
    out[metal::min(unsigned(((t * 4096u) + (h * 256u)) + d), (_buffer_sizes.size3 - 0 - 4) / 4)] = (_e101 / _e102) / (1.0 + metal::exp(-(gate)));
    return;
}
