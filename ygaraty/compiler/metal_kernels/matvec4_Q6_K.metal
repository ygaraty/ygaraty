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
struct type_10 {
    uint inner[4];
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
    uint i_1 = o_1 >> 2u;
    if (s_1 == 0u) {
        uint _e11 = w[metal::min(unsigned(i_1), (_buffer_sizes.size0 - 0 - 4) / 4)];
        return _e11;
    }
    uint _e14 = w[metal::min(unsigned(i_1), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint _e20 = w[metal::min(unsigned(i_1 + 1u), (_buffer_sizes.size0 - 0 - 4) / 4)];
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
    uint s_2 = (_e20 & 15u) | ((_e26 >> 6u) << 4u);
    uint _e35 = byte_at((b + j) + 4u, w, _buffer_sizes);
    uint _e39 = byte_at(b + j, w, _buffer_sizes);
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
    type_10 xb = {};
    uint t = 0u;
    metal::float4 acc = metal::float4(0.0);
    uint it = {};
    uint i = {};
    uint s = 8u;
    bool local = {};
    uint r = naga_div(li.x, 16u);
    uint k = naga_mod(li.x, 16u);
    uint row = ((wg.x + (wg.z * 65535u)) * 4u) + r;
    uint t0_ = wg.y * 4u;
    uint _e22 = p.tokens;
    uint n = metal::min(4u, _e22 - t0_);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e49 = t;
            t = _e49 + 1u;
        }
        loop_init = false;
        uint _e28 = t;
        if (_e28 < 4u) {
        } else {
            break;
        }
        {
            uint _e31 = t;
            uint _e33 = t;
            uint _e40 = p.x_stride;
            uint _e44 = p.x_offset;
            xb.inner[_e31] = naga_div(((t0_ + metal::min(_e33, n - 1u)) * _e40) + _e44, 4u);
        }
    }
    uint _e56 = p.rows;
    if (row < _e56) {
        uint _e60 = p.cols;
        uint items = naga_div(_e60, 64u);
        it = k;
        uint2 loop_bound_1 = uint2(4294967295u);
        bool loop_init_1 = true;
        while(true) {
            if (metal::all(loop_bound_1 == uint2(0u))) { break; }
            loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
            if (!loop_init_1) {
                uint _e292 = it;
                it = _e292 + 16u;
            }
            loop_init_1 = false;
            uint _e64 = it;
            if (_e64 < items) {
            } else {
                break;
            }
            {
                uint _e66 = it;
                uint sb = naga_div(_e66, 4u);
                uint _e69 = it;
                uint g = naga_mod(_e69, 4u);
                uint _e74 = p.row_bytes;
                uint b_1 = (row * _e74) + (sb * 210u);
                uint h = naga_div(g, 2u);
                uint c = naga_mod(g, 2u);
                float _e85 = half_at(b_1 + 208u, w, _buffer_sizes);
                uint si = ((b_1 + 192u) + (8u * h)) + (2u * c);
                float _e94 = sbyte_at(si, w, _buffer_sizes);
                float la = _e85 * _e94;
                float _e98 = sbyte_at(si + 1u, w, _buffer_sizes);
                float lb = _e85 * _e98;
                float _e102 = sbyte_at(si + 4u, w, _buffer_sizes);
                float ha = _e85 * _e102;
                float _e106 = sbyte_at(si + 5u, w, _buffer_sizes);
                float hb = _e85 * _e106;
                uint qo = (b_1 + (64u * h)) + (32u * c);
                uint ho = (b_1 + 128u) + (32u * h);
                uint el = (128u * h) + (32u * c);
                uint eh = el + 64u;
                uint xl = (sb * 64u) + naga_div(el, 4u);
                uint xh = (sb * 64u) + naga_div(eh, 4u);
                i = 0u;
                uint2 loop_bound_2 = uint2(4294967295u);
                bool loop_init_2 = true;
                while(true) {
                    if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                    loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                    if (!loop_init_2) {
                        uint _e290 = i;
                        i = _e290 + 1u;
                    }
                    loop_init_2 = false;
                    uint _e138 = i;
                    if (_e138 < 8u) {
                    } else {
                        break;
                    }
                    {
                        uint _e142 = i;
                        uint _e145 = word_at(qo + (4u * _e142), w, _buffer_sizes);
                        metal::uint4 _e146 = bytes4_(_e145);
                        uint _e148 = i;
                        uint _e151 = word_at(ho + (4u * _e148), w, _buffer_sizes);
                        metal::uint4 _e152 = bytes4_(_e151);
                        uint _e153 = i;
                        float sl = (_e153 >= 4u) ? lb : la;
                        uint _e157 = i;
                        float sh = (_e157 >= 4u) ? hb : ha;
                        metal::float4 lo = sl * (static_cast<metal::float4>((_e146 & metal::uint4(15u)) | (((_e152 >> metal::uint4(2u * c)) & metal::uint4(3u)) << metal::uint4(4u))) - metal::float4(32.0));
                        metal::float4 hi = sh * (static_cast<metal::float4>((_e146 >> metal::uint4(4u)) | (((_e152 >> metal::uint4(4u + (2u * c))) & metal::uint4(3u)) << metal::uint4(4u))) - metal::float4(32.0));
                        float _e202 = acc.x;
                        uint _e205 = xb.inner[0];
                        uint _e207 = i;
                        metal::float4 _e210 = x[metal::min(unsigned((_e205 + xl) + _e207), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e214 = xb.inner[0];
                        uint _e216 = i;
                        metal::float4 _e219 = x[metal::min(unsigned((_e214 + xh) + _e216), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.x = _e202 + (metal::dot(lo, _e210) + metal::dot(hi, _e219));
                        float _e224 = acc.y;
                        uint _e227 = xb.inner[1];
                        uint _e229 = i;
                        metal::float4 _e232 = x[metal::min(unsigned((_e227 + xl) + _e229), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e236 = xb.inner[1];
                        uint _e238 = i;
                        metal::float4 _e241 = x[metal::min(unsigned((_e236 + xh) + _e238), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.y = _e224 + (metal::dot(lo, _e232) + metal::dot(hi, _e241));
                        float _e246 = acc.z;
                        uint _e249 = xb.inner[2];
                        uint _e251 = i;
                        metal::float4 _e254 = x[metal::min(unsigned((_e249 + xl) + _e251), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e258 = xb.inner[2];
                        uint _e260 = i;
                        metal::float4 _e263 = x[metal::min(unsigned((_e258 + xh) + _e260), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.z = _e246 + (metal::dot(lo, _e254) + metal::dot(hi, _e263));
                        float _e268 = acc.w;
                        uint _e271 = xb.inner[3];
                        uint _e273 = i;
                        metal::float4 _e276 = x[metal::min(unsigned((_e271 + xl) + _e273), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e280 = xb.inner[3];
                        uint _e282 = i;
                        metal::float4 _e285 = x[metal::min(unsigned((_e280 + xh) + _e282), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.w = _e268 + (metal::dot(lo, _e276) + metal::dot(hi, _e285));
                    }
                }
            }
        }
    }
    metal::float4 _e298 = acc;
    part.inner[li.x] = _e298;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_3 = uint2(4294967295u);
    bool loop_init_3 = true;
    while(true) {
        if (metal::all(loop_bound_3 == uint2(0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_3) {
            uint _e317 = s;
            s = _e317 >> 1u;
        }
        loop_init_3 = false;
        uint _e301 = s;
        if (_e301 > 0u) {
        } else {
            break;
        }
        {
            uint _e304 = s;
            if (k < _e304) {
                metal::float4 _e309 = part.inner[li.x];
                uint _e312 = s;
                metal::float4 _e315 = part.inner[li.x + _e312];
                part.inner[li.x] = _e309 + _e315;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    uint _e322 = p.rows;
    if (row < _e322) {
        local = k < n;
    } else {
        local = false;
    }
    bool _e328 = local;
    if (_e328) {
        uint _e332 = p.y_stride;
        uint _e336 = p.y_offset;
        uint _e340 = p.row_base;
        uint i_2 = ((((t0_ + k) * _e332) + _e336) + _e340) + row;
        uint _e345 = p.accumulate;
        if (_e345 == 1u) {
            float _e352 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
            float _e358 = part.inner[r * 16u][k];
            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e352 + _e358;
            return;
        } else {
            float _e367 = part.inner[r * 16u][k];
            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e367;
            return;
        }
    } else {
        return;
    }
}
