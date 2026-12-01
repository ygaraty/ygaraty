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
    metal::float4 inner[1024];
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
    uint s = (o_1 & 3u) * 8u;
    uint i_1 = o_1 >> 2u;
    if (s == 0u) {
        uint _e11 = w[metal::min(unsigned(i_1), (_buffer_sizes.size0 - 0 - 4) / 4)];
        return _e11;
    }
    uint _e14 = w[metal::min(unsigned(i_1), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint _e20 = w[metal::min(unsigned(i_1 + 1u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    return (_e14 >> s) | (_e20 << (32u - s));
}

metal::uint4 bytes4_(
    uint v_1
) {
    return (metal::uint4(v_1) >> metal::uint4(0u, 8u, 16u, 24u)) & metal::uint4(255u);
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
    uint s_1 = (_e20 & 15u) | ((_e26 >> 6u) << 4u);
    uint _e35 = byte_at((b + j_1) + 4u, w, _buffer_sizes);
    uint _e39 = byte_at(b + j_1, w, _buffer_sizes);
    uint m = (_e35 >> 4u) | ((_e39 >> 6u) << 4u);
    return metal::float2(static_cast<float>(s_1), static_cast<float>(m));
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
, threadgroup type_8& xs
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        xs = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 a0_ = metal::float4(0.0);
    metal::float4 a1_ = metal::float4(0.0);
    metal::float4 a2_ = metal::float4(0.0);
    metal::float4 a3_ = metal::float4(0.0);
    uint sb = 0u;
    uint j = {};
    metal::float4 v = {};
    uint i = {};
    uint k = 0u;
    uint r = naga_div(li.x, 4u);
    uint g = naga_mod(li.x, 4u);
    uint row = (wg.x * 16u) + r;
    uint t0_ = wg.y * 16u;
    uint _e29 = p.cols;
    uint blocks = naga_div(_e29, 256u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e420 = sb;
            sb = _e420 + 1u;
        }
        loop_init = false;
        uint _e34 = sb;
        if (_e34 < blocks) {
        } else {
            break;
        }
        {
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            j = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e80 = j;
                    j = _e80 + 1u;
                }
                loop_init_1 = false;
                uint _e38 = j;
                if (_e38 < 16u) {
                } else {
                    break;
                }
                {
                    v = metal::float4(0.0);
                    uint _e44 = j;
                    uint _e48 = p.tokens;
                    if ((t0_ + _e44) < _e48) {
                        uint _e51 = j;
                        uint _e55 = p.x_stride;
                        uint _e59 = p.x_offset;
                        uint _e63 = sb;
                        metal::float4 _e70 = x[metal::min(unsigned((naga_div(((t0_ + _e51) * _e55) + _e59, 4u) + (_e63 * 64u)) + li.x), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        v = _e70;
                    }
                    uint _e72 = j;
                    metal::float4 _e78 = v;
                    xs.inner[(_e72 * 64u) + li.x] = _e78;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            uint _e84 = p.rows;
            if (row < _e84) {
                uint _e88 = p.row_bytes;
                uint _e90 = sb;
                uint b_1 = (row * _e88) + (_e90 * 144u);
                float _e94 = half_at(b_1, w, _buffer_sizes);
                float _e97 = half_at(b_1 + 2u, w, _buffer_sizes);
                metal::float2 _e102 = scale_min(b_1 + 4u, 2u * g, w, _buffer_sizes);
                metal::float2 _e109 = scale_min(b_1 + 4u, (2u * g) + 1u, w, _buffer_sizes);
                float sl = _e94 * _e102.x;
                float ml = _e97 * _e102.y;
                float sh = _e94 * _e109.x;
                float mh = _e97 * _e109.y;
                uint qo = (b_1 + 16u) + (32u * g);
                uint el = 64u * g;
                uint eh = el + 32u;
                i = 0u;
                uint2 loop_bound_2 = uint2(4294967295u);
                bool loop_init_2 = true;
                while(true) {
                    if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                    loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                    if (!loop_init_2) {
                        uint _e417 = i;
                        i = _e417 + 1u;
                    }
                    loop_init_2 = false;
                    uint _e129 = i;
                    if (_e129 < 8u) {
                    } else {
                        break;
                    }
                    {
                        uint _e133 = i;
                        uint _e136 = word_at(qo + (4u * _e133), w, _buffer_sizes);
                        metal::uint4 _e137 = bytes4_(_e136);
                        metal::float4 lo = (sl * static_cast<metal::float4>(_e137 & metal::uint4(15u))) - metal::float4(ml);
                        metal::float4 hi = (sh * static_cast<metal::float4>(_e137 >> metal::uint4(4u))) - metal::float4(mh);
                        uint _e154 = i;
                        uint cl = naga_div(el, 4u) + _e154;
                        uint _e158 = i;
                        uint ch = naga_div(eh, 4u) + _e158;
                        float _e161 = a0_.x;
                        metal::float4 _e166 = xs.inner[0u + cl];
                        metal::float4 _e172 = xs.inner[0u + ch];
                        a0_.x = _e161 + (metal::dot(lo, _e166) + metal::dot(hi, _e172));
                        float _e177 = a0_.y;
                        metal::float4 _e182 = xs.inner[64u + cl];
                        metal::float4 _e188 = xs.inner[64u + ch];
                        a0_.y = _e177 + (metal::dot(lo, _e182) + metal::dot(hi, _e188));
                        float _e193 = a0_.z;
                        metal::float4 _e198 = xs.inner[128u + cl];
                        metal::float4 _e204 = xs.inner[128u + ch];
                        a0_.z = _e193 + (metal::dot(lo, _e198) + metal::dot(hi, _e204));
                        float _e209 = a0_.w;
                        metal::float4 _e214 = xs.inner[192u + cl];
                        metal::float4 _e220 = xs.inner[192u + ch];
                        a0_.w = _e209 + (metal::dot(lo, _e214) + metal::dot(hi, _e220));
                        float _e225 = a1_.x;
                        metal::float4 _e230 = xs.inner[256u + cl];
                        metal::float4 _e236 = xs.inner[256u + ch];
                        a1_.x = _e225 + (metal::dot(lo, _e230) + metal::dot(hi, _e236));
                        float _e241 = a1_.y;
                        metal::float4 _e246 = xs.inner[320u + cl];
                        metal::float4 _e252 = xs.inner[320u + ch];
                        a1_.y = _e241 + (metal::dot(lo, _e246) + metal::dot(hi, _e252));
                        float _e257 = a1_.z;
                        metal::float4 _e262 = xs.inner[384u + cl];
                        metal::float4 _e268 = xs.inner[384u + ch];
                        a1_.z = _e257 + (metal::dot(lo, _e262) + metal::dot(hi, _e268));
                        float _e273 = a1_.w;
                        metal::float4 _e278 = xs.inner[448u + cl];
                        metal::float4 _e284 = xs.inner[448u + ch];
                        a1_.w = _e273 + (metal::dot(lo, _e278) + metal::dot(hi, _e284));
                        float _e289 = a2_.x;
                        metal::float4 _e294 = xs.inner[512u + cl];
                        metal::float4 _e300 = xs.inner[512u + ch];
                        a2_.x = _e289 + (metal::dot(lo, _e294) + metal::dot(hi, _e300));
                        float _e305 = a2_.y;
                        metal::float4 _e310 = xs.inner[576u + cl];
                        metal::float4 _e316 = xs.inner[576u + ch];
                        a2_.y = _e305 + (metal::dot(lo, _e310) + metal::dot(hi, _e316));
                        float _e321 = a2_.z;
                        metal::float4 _e326 = xs.inner[640u + cl];
                        metal::float4 _e332 = xs.inner[640u + ch];
                        a2_.z = _e321 + (metal::dot(lo, _e326) + metal::dot(hi, _e332));
                        float _e337 = a2_.w;
                        metal::float4 _e342 = xs.inner[704u + cl];
                        metal::float4 _e348 = xs.inner[704u + ch];
                        a2_.w = _e337 + (metal::dot(lo, _e342) + metal::dot(hi, _e348));
                        float _e353 = a3_.x;
                        metal::float4 _e358 = xs.inner[768u + cl];
                        metal::float4 _e364 = xs.inner[768u + ch];
                        a3_.x = _e353 + (metal::dot(lo, _e358) + metal::dot(hi, _e364));
                        float _e369 = a3_.y;
                        metal::float4 _e374 = xs.inner[832u + cl];
                        metal::float4 _e380 = xs.inner[832u + ch];
                        a3_.y = _e369 + (metal::dot(lo, _e374) + metal::dot(hi, _e380));
                        float _e385 = a3_.z;
                        metal::float4 _e390 = xs.inner[896u + cl];
                        metal::float4 _e396 = xs.inner[896u + ch];
                        a3_.z = _e385 + (metal::dot(lo, _e390) + metal::dot(hi, _e396));
                        float _e401 = a3_.w;
                        metal::float4 _e406 = xs.inner[960u + cl];
                        metal::float4 _e412 = xs.inner[960u + ch];
                        a3_.w = _e401 + (metal::dot(lo, _e406) + metal::dot(hi, _e412));
                    }
                }
            }
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 _e429 = a0_;
    xs.inner[(li.x * 4u) + 0u] = _e429;
    metal::float4 _e437 = a1_;
    xs.inner[(li.x * 4u) + 1u] = _e437;
    metal::float4 _e445 = a2_;
    xs.inner[(li.x * 4u) + 2u] = _e445;
    metal::float4 _e453 = a3_;
    xs.inner[(li.x * 4u) + 3u] = _e453;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint rr = naga_div(li.x, 4u);
    uint qq = naga_mod(li.x, 4u);
    uint orow = (wg.x * 16u) + rr;
    metal::float4 _e471 = xs.inner[((rr * 4u) * 4u) + qq];
    metal::float4 _e481 = xs.inner[(((rr * 4u) + 1u) * 4u) + qq];
    metal::float4 _e492 = xs.inner[(((rr * 4u) + 2u) * 4u) + qq];
    metal::float4 _e503 = xs.inner[(((rr * 4u) + 3u) * 4u) + qq];
    metal::float4 s_2 = ((_e471 + _e481) + _e492) + _e503;
    uint _e507 = p.rows;
    if (orow < _e507) {
        uint2 loop_bound_3 = uint2(4294967295u);
        bool loop_init_3 = true;
        while(true) {
            if (metal::all(loop_bound_3 == uint2(0u))) { break; }
            loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
            if (!loop_init_3) {
                uint _e554 = k;
                k = _e554 + 1u;
            }
            loop_init_3 = false;
            uint _e511 = k;
            if (_e511 < 4u) {
            } else {
                break;
            }
            {
                uint _e517 = k;
                uint t = (t0_ + (4u * qq)) + _e517;
                uint _e521 = p.tokens;
                if (t < _e521) {
                    uint _e525 = p.y_stride;
                    uint _e529 = p.y_offset;
                    uint _e533 = p.row_base;
                    uint i_2 = (((t * _e525) + _e529) + _e533) + orow;
                    uint _e538 = p.accumulate;
                    if (_e538 == 1u) {
                        float _e545 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        uint _e546 = k;
                        y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e545 + s_2[_e546];
                    } else {
                        uint _e551 = k;
                        y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = s_2[_e551];
                    }
                }
            }
        }
        return;
    } else {
        return;
    }
}
