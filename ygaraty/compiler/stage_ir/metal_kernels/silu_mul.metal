// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
};

struct P {
    uint n;
    uint p0_;
    uint p1_;
    uint p2_;
};
typedef float type_2[1];

struct main_Input {
};
kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_2 const& a [[buffer(0)]]
, device type_2& y [[buffer(1)]]
, constant P& p [[buffer(2)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    uint i = gid.x + (gid.y * 16776960u);
    uint _e8 = p.n;
    if (i >= _e8) {
        return;
    }
    float v = a[metal::min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)];
    float _e22 = y[metal::min(unsigned(i), (_buffer_sizes.size1 - 0 - 4) / 4)];
    y[metal::min(unsigned(i), (_buffer_sizes.size1 - 0 - 4) / 4)] = (v / (1.0 + metal::exp(-(v)))) * _e22;
    return;
}
