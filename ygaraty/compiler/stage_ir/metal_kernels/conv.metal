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
    uint channels;
    uint p0_;
    uint p1_;
};
typedef float type_2[1];

float input(
    int t,
    uint c,
    device type_2 const& x,
    device type_2 const& state,
    constant P& p,
    constant _mslBufferSizes& _buffer_sizes
) {
    if (t >= 0) {
        uint _e8 = p.channels;
        float _e12 = x[metal::min(unsigned((static_cast<uint>(t) * _e8) + c), (_buffer_sizes.size0 - 0 - 4) / 4)];
        return _e12;
    }
    uint _e19 = p.channels;
    float _e23 = state[metal::min(unsigned((static_cast<uint>(as_type<int>(as_type<uint>(3) + as_type<uint>(t))) * _e19) + c), (_buffer_sizes.size2 - 0 - 4) / 4)];
    return _e23;
}

struct main_Input {
};
kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_2 const& x [[buffer(0)]]
, device type_2 const& wt [[buffer(1)]]
, device type_2 const& state [[buffer(2)]]
, device type_2& y [[buffer(3)]]
, constant P& p [[buffer(4)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    bool local = {};
    float s = 0.0;
    uint k = 0u;
    uint c_1 = gid.x;
    uint t_1 = gid.y;
    uint _e5 = p.channels;
    if (!((c_1 >= _e5))) {
        uint _e12 = p.tokens;
        local = t_1 >= _e12;
    } else {
        local = true;
    }
    bool _e15 = local;
    if (_e15) {
        return;
    }
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e41 = k;
            k = _e41 + 1u;
        }
        loop_init = false;
        uint _e20 = k;
        if (_e20 < 4u) {
        } else {
            break;
        }
        {
            float _e23 = s;
            uint _e27 = k;
            float _e30 = wt[metal::min(unsigned((c_1 * 4u) + _e27), (_buffer_sizes.size1 - 0 - 4) / 4)];
            uint _e32 = k;
            float _e37 = input(as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(t_1)) + as_type<uint>(static_cast<int>(_e32)))) - as_type<uint>(3)), c_1, x, state, p, _buffer_sizes);
            s = _e23 + (_e30 * _e37);
        }
    }
    uint _e46 = p.channels;
    float _e50 = s;
    float _e51 = s;
    y[metal::min(unsigned((t_1 * _e46) + c_1), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e50 / (1.0 + metal::exp(-(_e51)));
    return;
}
