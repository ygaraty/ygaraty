// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
};

struct P {
    uint tokens;
    uint heads;
    uint stride;
    uint head_stride;
    uint position;
    uint p0_;
    uint p1_;
    uint p2_;
};
typedef float type_2[1];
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
, device type_2& x [[buffer(0)]]
, device type_2 const& inv_freq [[buffer(1)]]
, constant P& p [[buffer(2)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    uint _e5 = p.heads;
    uint t = naga_div(wg.x, _e5);
    uint _e10 = p.heads;
    uint h = naga_mod(wg.x, _e10);
    uint i = li.x;
    uint _e15 = p.position;
    float _e20 = inv_freq[metal::min(unsigned(i), (_buffer_sizes.size1 - 0 - 4) / 4)];
    float angle = static_cast<float>(_e15 + t) * _e20;
    float c = metal::cos(angle);
    float s = metal::sin(angle);
    uint _e26 = p.stride;
    uint _e30 = p.head_stride;
    uint b = (t * _e26) + (h * _e30);
    float x1_ = x[metal::min(unsigned(b + i), (_buffer_sizes.size0 - 0 - 4) / 4)];
    float x2_ = x[metal::min(unsigned((b + i) + 32u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    x[metal::min(unsigned(b + i), (_buffer_sizes.size0 - 0 - 4) / 4)] = (x1_ * c) - (x2_ * s);
    x[metal::min(unsigned((b + i) + 32u), (_buffer_sizes.size0 - 0 - 4) / 4)] = (x2_ * c) + (x1_ * s);
    return;
}
