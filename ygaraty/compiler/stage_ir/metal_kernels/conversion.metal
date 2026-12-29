// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
};

typedef float type_4[1];
typedef uint type_5[1];

uint f16_bits(
    float v
) {
    bool local = {};
    bool local_1 = {};
    uint b = as_type<uint>(v);
    uint sign = (b >> 16u) & 32768u;
    uint a = b & 2147483647u;
    if (a >= 2139095040u) {
        return (sign | 31744u) | ((a > 2139095040u) ? 512u : 0u);
    }
    if (a >= 1199566848u) {
        return sign | 31744u;
    }
    if (a < 947912704u) {
        if (a < 855638016u) {
            return sign;
        }
        uint shift = 126u - (a >> 23u);
        uint m = (a & 8388607u) | 8388608u;
        uint q = m >> shift;
        uint rem = m & ((1u << shift) - 1u);
        uint half_ = 1u << (shift - 1u);
        if (!((rem > half_))) {
            if (rem == half_) {
                local_1 = (q & 1u) == 1u;
            } else {
                local_1 = false;
            }
            bool _e58 = local_1;
            local = _e58;
        } else {
            local = true;
        }
        bool _e60 = local;
        return sign | (q + (_e60 ? 1u : 0u));
    }
    return sign | ((((a + 4095u) + ((a >> 13u) & 1u)) - 939524096u) >> 13u);
}

float f16_value(
    uint h
) {
    uint s = (h & 32768u) << 16u;
    uint e = (h >> 10u) & 31u;
    uint m_1 = h & 1023u;
    if (e == 0u) {
        return as_type<float>(s | as_type<uint>(static_cast<float>(m_1) * 0.000000059604645));
    }
    if (e == 31u) {
        return as_type<float>((s | 2139095040u) | (m_1 << 13u));
    }
    return as_type<float>((s | ((e + 112u) << 23u)) | (m_1 << 13u));
}

metal::float2 f16x2_(
    uint u
) {
    float _e3 = f16_value(u & 65535u);
    float _e6 = f16_value(u >> 16u);
    return metal::float2(_e3, _e6);
}

struct main_Input {
};
kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_4 const& x [[buffer(0)]]
, device type_5& z [[buffer(1)]]
, device type_4& back [[buffer(2)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    uint i = gid.x;
    if (i < {{pairs}}u) {
        float _e8 = x[metal::min(unsigned(2u * i), (_buffer_sizes.size0 - 0 - 4) / 4)];
        uint _e9 = f16_bits(_e8);
        float _e16 = x[metal::min(unsigned((2u * i) + 1u), (_buffer_sizes.size0 - 0 - 4) / 4)];
        uint _e17 = f16_bits(_e16);
        uint u_1 = _e9 | (_e17 << 16u);
        z[metal::min(unsigned(i), (_buffer_sizes.size1 - 0 - 4) / 4)] = u_1;
        metal::float2 _e23 = f16x2_(u_1);
        back[metal::min(unsigned(2u * i), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e23.x;
        back[metal::min(unsigned((2u * i) + 1u), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e23.y;
        return;
    } else {
        return;
    }
}
