// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
};

struct P {
    uint first;
    uint count;
    uint cols;
    uint row_bytes;
    uint tokens;
    uint p0_;
    uint p1_;
    uint p2_;
};
typedef uint type_1[1];
typedef float type_3[1];

uint byte_at(
    uint o,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e5 = w[metal::min(unsigned(o >> 2u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    return (_e5 >> ((o & 3u) * 8u)) & 255u;
}

uint word_at(
    uint o_1,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint s = (o_1 & 3u) * 8u;
    uint i = o_1 >> 2u;
    if (s == 0u) {
        uint _e11 = w[metal::min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)];
        return _e11;
    }
    uint _e14 = w[metal::min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint _e20 = w[metal::min(unsigned(i + 1u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    return (_e14 >> s) | (_e20 << (32u - s));
}

metal::uint4 bytes4_(
    uint v
) {
    return (metal::uint4(v) >> metal::uint4(0u, 8u, 16u, 24u)) & metal::uint4(255u);
}

float half_at(
    uint o_2,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = byte_at(o_2, w, _buffer_sizes);
    uint _e4 = byte_at(o_2 + 1u, w, _buffer_sizes);
    return float2(as_type<half2>((_e1 | (_e4 << 8u)))).x;
}

float sbyte_at(
    uint o_3,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = byte_at(o_3, w, _buffer_sizes);
    return static_cast<float>(as_type<int>(_e1 << 24u) >> 24u);
}

metal::float2 scale_min(
    uint b,
    uint j,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    if (j < 4u) {
        uint _e5 = byte_at(b + j, w, _buffer_sizes);
        uint _e12 = byte_at((b + j) + 4u, w, _buffer_sizes);
        return metal::float2(static_cast<float>(_e5 & 63u), static_cast<float>(_e12 & 63u));
    }
    uint _e20 = byte_at((b + j) + 4u, w, _buffer_sizes);
    uint _e26 = byte_at((b + j) - 4u, w, _buffer_sizes);
    uint s_1 = (_e20 & 15u) | ((_e26 >> 6u) << 4u);
    uint _e35 = byte_at((b + j) + 4u, w, _buffer_sizes);
    uint _e39 = byte_at(b + j, w, _buffer_sizes);
    uint m = (_e35 >> 4u) | ((_e39 >> 6u) << 4u);
    return metal::float2(static_cast<float>(s_1), static_cast<float>(m));
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

float deq(
    uint base,
    uint e_1,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint b_1 = base + (naga_div(e_1, 256u) * 210u);
    uint j_1 = naga_mod(e_1, 256u);
    uint h = naga_div(j_1, 128u);
    uint r = naga_mod(j_1, 128u);
    uint _e19 = byte_at((b_1 + (h * 64u)) + naga_mod(r, 64u), w, _buffer_sizes);
    uint lo = (_e19 >> (naga_div(r, 64u) * 4u)) & 15u;
    uint _e35 = byte_at(((b_1 + 128u) + (h * 32u)) + naga_mod(r, 32u), w, _buffer_sizes);
    uint hi = (_e35 >> (naga_div(r, 32u) * 2u)) & 3u;
    float q = static_cast<float>(as_type<int>(as_type<uint>(static_cast<int>(lo | (hi << 4u))) - as_type<uint>(32)));
    float _e52 = half_at(b_1 + 208u, w, _buffer_sizes);
    float _e58 = sbyte_at((b_1 + 192u) + naga_div(j_1, 16u), w, _buffer_sizes);
    return (_e52 * _e58) * q;
}

struct main_Input {
};
kernel void main_(
  metal::uint3 wg [[threadgroup_position_in_grid]]
, metal::uint3 li [[thread_position_in_threadgroup]]
, device type_1 const& w [[buffer(0)]]
, device type_1 const& ids [[buffer(1)]]
, device type_3& y [[buffer(2)]]
, constant P& p [[buffer(3)]]
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    bool local = {};
    uint e = {};
    uint t = wg.x;
    uint id = ids[metal::min(unsigned(t), (_buffer_sizes.size1 - 0 - 4) / 4)];
    uint _e8 = p.first;
    if (!((id < _e8))) {
        uint _e15 = p.first;
        uint _e18 = p.count;
        local = id >= (_e15 + _e18);
    } else {
        local = true;
    }
    bool _e22 = local;
    if (_e22) {
        return;
    }
    uint _e25 = p.first;
    uint _e29 = p.row_bytes;
    uint base_1 = (id - _e25) * _e29;
    e = li.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e48 = e;
            e = _e48 + 256u;
        }
        loop_init = false;
        uint _e33 = e;
        uint _e36 = p.cols;
        if (_e33 < _e36) {
        } else {
            break;
        }
        {
            uint _e41 = p.cols;
            uint _e43 = e;
            uint _e46 = e;
            float _e47 = deq(base_1, _e46, w, _buffer_sizes);
            y[metal::min(unsigned((t * _e41) + _e43), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e47;
        }
    }
    return;
}
