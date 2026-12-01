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
    uint channels;
    uint p0_;
    uint p1_;
};
typedef float type_2[1];
struct type_4 {
    float inner[3];
};

struct main_Input {
};
kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_2 const& x [[buffer(0)]]
, device type_2& state [[buffer(1)]]
, constant P& p [[buffer(2)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    type_4 v = {};
    int i = 0;
    uint i_1 = 0u;
    uint c = gid.x;
    uint _e4 = p.channels;
    if (c >= _e4) {
        return;
    }
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            int _e47 = i;
            i = as_type<int>(as_type<uint>(_e47) + as_type<uint>(1));
        }
        loop_init = false;
        int _e9 = i;
        if (_e9 < 3) {
        } else {
            break;
        }
        {
            uint _e14 = p.tokens;
            int _e18 = i;
            int t = as_type<int>(as_type<uint>(as_type<int>(as_type<uint>(static_cast<int>(_e14)) - as_type<uint>(3))) + as_type<uint>(_e18));
            if (t >= 0) {
                int _e22 = i;
                uint _e28 = p.channels;
                float _e32 = x[metal::min(unsigned((static_cast<uint>(t) * _e28) + c), (_buffer_sizes.size0 - 0 - 4) / 4)];
                v.inner[_e22] = _e32;
            } else {
                int _e33 = i;
                uint _e41 = p.channels;
                float _e45 = state[metal::min(unsigned((static_cast<uint>(as_type<int>(as_type<uint>(3) + as_type<uint>(t))) * _e41) + c), (_buffer_sizes.size1 - 0 - 4) / 4)];
                v.inner[_e33] = _e45;
            }
        }
    }
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e66 = i_1;
            i_1 = _e66 + 1u;
        }
        loop_init_1 = false;
        uint _e51 = i_1;
        if (_e51 < 3u) {
        } else {
            break;
        }
        {
            uint _e55 = i_1;
            uint _e58 = p.channels;
            uint _e62 = i_1;
            float _e64 = v.inner[_e62];
            state[metal::min(unsigned((_e55 * _e58) + c), (_buffer_sizes.size1 - 0 - 4) / 4)] = _e64;
        }
    }
    return;
}
