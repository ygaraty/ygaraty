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
    uint rows;
    uint cols;
    uint tokens;
    uint row_bytes;
    uint x_stride;
    uint x_offset;
    uint y_stride;
    uint y_offset;
    uint accumulate;
    uint row_base;
    uint p1_;
    uint p2_;
};
typedef uint type_1[1];
typedef metal::float4 type_4[1];
typedef float type_5[1];
struct type_8 {
    metal::float4 inner[64];
};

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
    uint s_1 = (o_1 & 3u) * 8u;
    uint i = o_1 >> 2u;
    if (s_1 == 0u) {
        uint _e11 = w[metal::min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)];
        return _e11;
    }
    uint _e14 = w[metal::min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint _e20 = w[metal::min(unsigned(i + 1u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    return (_e14 >> s_1) | (_e20 << (32u - s_1));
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
    uint j_1,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    if (j_1 < 4u) {
        uint _e5 = byte_at(b + j_1, w, _buffer_sizes);
        uint _e12 = byte_at((b + j_1) + 4u, w, _buffer_sizes);
        return metal::float2(static_cast<float>(_e5 & 63u), static_cast<float>(_e12 & 63u));
    }
    uint _e20 = byte_at((b + j_1) + 4u, w, _buffer_sizes);
    uint _e26 = byte_at((b + j_1) - 4u, w, _buffer_sizes);
    uint s_2 = (_e20 & 15u) | ((_e26 >> 6u) << 4u);
    uint _e35 = byte_at((b + j_1) + 4u, w, _buffer_sizes);
    uint _e39 = byte_at(b + j_1, w, _buffer_sizes);
    uint m = (_e35 >> 4u) | ((_e39 >> 6u) << 4u);
    return metal::float2(static_cast<float>(s_2), static_cast<float>(m));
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
  metal::uint3 wg [[threadgroup_position_in_grid]]
, metal::uint3 li [[thread_position_in_threadgroup]]
, device type_1 const& w [[buffer(0)]]
, device type_4 const& x [[buffer(1)]]
, device type_5& y [[buffer(2)]]
, constant P& p [[buffer(3)]]
, threadgroup type_8& part
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        part = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 acc = metal::float4(0.0);
    uint it = {};
    uint j = {};
    uint s = 8u;
    bool local = {};
    uint r = naga_div(li.x, 16u);
    uint k = naga_mod(li.x, 16u);
    uint row = ((wg.x + (wg.z * 65535u)) * 4u) + r;
    uint _e18 = p.x_offset;
    uint xb = naga_div(_e18, 4u);
    uint _e26 = p.rows;
    if (row < _e26) {
        uint _e30 = p.cols;
        uint items = naga_div(_e30, 64u);
        uint part_i = naga_mod(k, 4u);
        it = naga_div(k, 4u);
        uint2 loop_bound = uint2(4294967295u);
        bool loop_init = true;
        while(true) {
            if (metal::all(loop_bound == uint2(0u))) { break; }
            loop_bound -= uint2(loop_bound.y == 0u, 1u);
            if (!loop_init) {
                uint _e133 = it;
                it = _e133 + 4u;
            }
            loop_init = false;
            uint _e38 = it;
            if (_e38 < items) {
            } else {
                break;
            }
            {
                uint _e40 = it;
                uint sb = naga_div(_e40, 4u);
                uint _e43 = it;
                uint g = naga_mod(_e43, 4u);
                uint _e48 = p.row_bytes;
                uint b_1 = (row * _e48) + (sb * 272u);
                uint qa = b_1 + (68u * g);
                float _e56 = half_at(qa, w, _buffer_sizes);
                float _e59 = half_at(qa + 34u, w, _buffer_sizes);
                uint qo = qa + 2u;
                uint ho = qa + 36u;
                uint el = 64u * g;
                uint eh = el + 32u;
                uint xl = (xb + (sb * 64u)) + naga_div(el, 4u);
                uint xh = (xb + (sb * 64u)) + naga_div(eh, 4u);
                j = 0u;
                uint2 loop_bound_1 = uint2(4294967295u);
                bool loop_init_1 = true;
                while(true) {
                    if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                    loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                    if (!loop_init_1) {
                        uint _e131 = j;
                        j = _e131 + 1u;
                    }
                    loop_init_1 = false;
                    uint _e82 = j;
                    if (_e82 < 2u) {
                    } else {
                        break;
                    }
                    {
                        uint _e87 = j;
                        uint i_1 = (part_i * 2u) + _e87;
                        uint _e92 = word_at(qo + (4u * i_1), w, _buffer_sizes);
                        metal::uint4 _e93 = bytes4_(_e92);
                        metal::int4 lv = as_type<metal::int4>(_e93 << metal::uint4(24u)) >> metal::uint4(24u);
                        uint _e104 = word_at(ho + (4u * i_1), w, _buffer_sizes);
                        metal::uint4 _e105 = bytes4_(_e104);
                        metal::int4 hv = as_type<metal::int4>(_e105 << metal::uint4(24u)) >> metal::uint4(24u);
                        metal::float4 lo = _e56 * static_cast<metal::float4>(lv);
                        metal::float4 hi = _e59 * static_cast<metal::float4>(hv);
                        metal::float4 _e117 = acc;
                        metal::float4 _e121 = x[metal::min(unsigned(xl + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        metal::float4 _e126 = x[metal::min(unsigned(xh + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc = _e117 + ((lo * _e121) + (hi * _e126));
                    }
                }
            }
        }
    }
    metal::float4 _e139 = acc;
    part.inner[li.x] = _e139;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_2 = uint2(4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_2) {
            uint _e158 = s;
            s = _e158 >> 1u;
        }
        loop_init_2 = false;
        uint _e142 = s;
        if (_e142 > 0u) {
        } else {
            break;
        }
        {
            uint _e145 = s;
            if (k < _e145) {
                metal::float4 _e150 = part.inner[li.x];
                uint _e153 = s;
                metal::float4 _e156 = part.inner[li.x + _e153];
                part.inner[li.x] = _e150 + _e156;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    uint _e163 = p.rows;
    if (row < _e163) {
        local = k == 0u;
    } else {
        local = false;
    }
    bool _e170 = local;
    if (_e170) {
        uint _e174 = p.y_stride;
        uint _e178 = p.y_offset;
        uint _e182 = p.row_base;
        uint i_2 = (((0u * _e174) + _e178) + _e182) + row;
        uint _e187 = p.accumulate;
        if (_e187 == 1u) {
            float _e194 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
            metal::float4 _e198 = part.inner[li.x];
            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e194 + metal::dot(_e198, metal::float4(1.0));
            return;
        } else {
            metal::float4 _e208 = part.inner[li.x];
            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e208, metal::float4(1.0));
            return;
        }
    } else {
        return;
    }
}
