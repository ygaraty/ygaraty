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
                uint _e238 = it;
                it = _e238 + 16u;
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
                uint b_1 = (row * _e74) + (sb * 144u);
                float _e79 = half_at(b_1, w, _buffer_sizes);
                float _e82 = half_at(b_1 + 2u, w, _buffer_sizes);
                metal::float2 _e87 = scale_min(b_1 + 4u, 2u * g, w, _buffer_sizes);
                metal::float2 _e94 = scale_min(b_1 + 4u, (2u * g) + 1u, w, _buffer_sizes);
                float sl = _e79 * _e87.x;
                float ml = _e82 * _e87.y;
                float sh = _e79 * _e94.x;
                float mh = _e82 * _e94.y;
                uint qo = (b_1 + 16u) + (32u * g);
                uint el = 64u * g;
                uint eh = el + 32u;
                uint xl = (sb * 64u) + naga_div(el, 4u);
                uint xh = (sb * 64u) + naga_div(eh, 4u);
                i = 0u;
                uint2 loop_bound_2 = uint2(4294967295u);
                bool loop_init_2 = true;
                while(true) {
                    if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                    loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                    if (!loop_init_2) {
                        uint _e236 = i;
                        i = _e236 + 1u;
                    }
                    loop_init_2 = false;
                    uint _e124 = i;
                    if (_e124 < 8u) {
                    } else {
                        break;
                    }
                    {
                        uint _e128 = i;
                        uint _e131 = word_at(qo + (4u * _e128), w, _buffer_sizes);
                        metal::uint4 _e132 = bytes4_(_e131);
                        metal::float4 lo = (sl * static_cast<metal::float4>(_e132 & metal::uint4(15u))) - metal::float4(ml);
                        metal::float4 hi = (sh * static_cast<metal::float4>(_e132 >> metal::uint4(4u))) - metal::float4(mh);
                        float _e148 = acc.x;
                        uint _e151 = xb.inner[0];
                        uint _e153 = i;
                        metal::float4 _e156 = x[metal::min(unsigned((_e151 + xl) + _e153), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e160 = xb.inner[0];
                        uint _e162 = i;
                        metal::float4 _e165 = x[metal::min(unsigned((_e160 + xh) + _e162), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.x = _e148 + (metal::dot(lo, _e156) + metal::dot(hi, _e165));
                        float _e170 = acc.y;
                        uint _e173 = xb.inner[1];
                        uint _e175 = i;
                        metal::float4 _e178 = x[metal::min(unsigned((_e173 + xl) + _e175), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e182 = xb.inner[1];
                        uint _e184 = i;
                        metal::float4 _e187 = x[metal::min(unsigned((_e182 + xh) + _e184), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.y = _e170 + (metal::dot(lo, _e178) + metal::dot(hi, _e187));
                        float _e192 = acc.z;
                        uint _e195 = xb.inner[2];
                        uint _e197 = i;
                        metal::float4 _e200 = x[metal::min(unsigned((_e195 + xl) + _e197), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e204 = xb.inner[2];
                        uint _e206 = i;
                        metal::float4 _e209 = x[metal::min(unsigned((_e204 + xh) + _e206), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.z = _e192 + (metal::dot(lo, _e200) + metal::dot(hi, _e209));
                        float _e214 = acc.w;
                        uint _e217 = xb.inner[3];
                        uint _e219 = i;
                        metal::float4 _e222 = x[metal::min(unsigned((_e217 + xl) + _e219), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        uint _e226 = xb.inner[3];
                        uint _e228 = i;
                        metal::float4 _e231 = x[metal::min(unsigned((_e226 + xh) + _e228), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        acc.w = _e214 + (metal::dot(lo, _e222) + metal::dot(hi, _e231));
                    }
                }
            }
        }
    }
    metal::float4 _e244 = acc;
    part.inner[li.x] = _e244;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_3 = uint2(4294967295u);
    bool loop_init_3 = true;
    while(true) {
        if (metal::all(loop_bound_3 == uint2(0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_3) {
            uint _e263 = s;
            s = _e263 >> 1u;
        }
        loop_init_3 = false;
        uint _e247 = s;
        if (_e247 > 0u) {
        } else {
            break;
        }
        {
            uint _e250 = s;
            if (k < _e250) {
                metal::float4 _e255 = part.inner[li.x];
                uint _e258 = s;
                metal::float4 _e261 = part.inner[li.x + _e258];
                part.inner[li.x] = _e255 + _e261;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    uint _e268 = p.rows;
    if (row < _e268) {
        local = k < n;
    } else {
        local = false;
    }
    bool _e274 = local;
    if (_e274) {
        uint _e278 = p.y_stride;
        uint _e282 = p.y_offset;
        uint _e286 = p.row_base;
        uint i_2 = ((((t0_ + k) * _e278) + _e282) + _e286) + row;
        uint _e291 = p.accumulate;
        if (_e291 == 1u) {
            float _e298 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
            float _e304 = part.inner[r * 16u][k];
            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e298 + _e304;
            return;
        } else {
            float _e313 = part.inner[r * 16u][k];
            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e313;
            return;
        }
    } else {
        return;
    }
}
