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
    uint position;
    uint capacity;
    uint p0_;
};
typedef float type_2[1];
typedef uint type_3[1];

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
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 gid [[thread_position_in_grid]]
, device type_2 const& x [[buffer(0)]]
, device type_3& cache [[buffer(1)]]
, constant P& p [[buffer(2)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    uint t = gid.y;
    uint _e4 = p.tokens;
    if (t >= _e4) {
        return;
    }
    uint i = gid.x;
    uint g = naga_div(i, 128u);
    uint c = naga_mod(i, 128u);
    uint src = ((t * 1024u) + (g * 256u)) + (2u * c);
    uint _e22 = p.capacity;
    uint _e26 = p.position;
    float _e35 = x[metal::min(unsigned(src), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint _e36 = f16_bits(_e35);
    float _e41 = x[metal::min(unsigned(src + 1u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint _e42 = f16_bits(_e41);
    cache[metal::min(unsigned(((((g * _e22) + _e26) + t) * 128u) + c), (_buffer_sizes.size1 - 0 - 4) / 4)] = _e36 | (_e42 << 16u);
    return;
}
