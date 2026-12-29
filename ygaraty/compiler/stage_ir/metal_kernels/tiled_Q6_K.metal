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
            uint _e474 = sb;
            sb = _e474 + 1u;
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
                uint b_1 = (row * _e88) + (_e90 * 210u);
                uint h = naga_div(g, 2u);
                uint c = naga_mod(g, 2u);
                float _e100 = half_at(b_1 + 208u, w, _buffer_sizes);
                uint si = ((b_1 + 192u) + (8u * h)) + (2u * c);
                float _e109 = sbyte_at(si, w, _buffer_sizes);
                float la = _e100 * _e109;
                float _e113 = sbyte_at(si + 1u, w, _buffer_sizes);
                float lb = _e100 * _e113;
                float _e117 = sbyte_at(si + 4u, w, _buffer_sizes);
                float ha = _e100 * _e117;
                float _e121 = sbyte_at(si + 5u, w, _buffer_sizes);
                float hb = _e100 * _e121;
                uint qo = (b_1 + (64u * h)) + (32u * c);
                uint ho = (b_1 + 128u) + (32u * h);
                uint el = (128u * h) + (32u * c);
                uint eh = el + 64u;
                i = 0u;
                uint2 loop_bound_2 = uint2(4294967295u);
                bool loop_init_2 = true;
                while(true) {
                    if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                    loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                    if (!loop_init_2) {
                        uint _e471 = i;
                        i = _e471 + 1u;
                    }
                    loop_init_2 = false;
                    uint _e143 = i;
                    if (_e143 < 8u) {
                    } else {
                        break;
                    }
                    {
                        uint _e147 = i;
                        uint _e150 = word_at(qo + (4u * _e147), w, _buffer_sizes);
                        metal::uint4 _e151 = bytes4_(_e150);
                        uint _e153 = i;
                        uint _e156 = word_at(ho + (4u * _e153), w, _buffer_sizes);
                        metal::uint4 _e157 = bytes4_(_e156);
                        uint _e158 = i;
                        float sl = (_e158 >= 4u) ? lb : la;
                        uint _e162 = i;
                        float sh = (_e162 >= 4u) ? hb : ha;
                        metal::float4 lo = sl * (static_cast<metal::float4>((_e151 & metal::uint4(15u)) | (((_e157 >> metal::uint4(2u * c)) & metal::uint4(3u)) << metal::uint4(4u))) - metal::float4(32.0));
                        metal::float4 hi = sh * (static_cast<metal::float4>((_e151 >> metal::uint4(4u)) | (((_e157 >> metal::uint4(4u + (2u * c))) & metal::uint4(3u)) << metal::uint4(4u))) - metal::float4(32.0));
                        uint _e208 = i;
                        uint cl = naga_div(el, 4u) + _e208;
                        uint _e212 = i;
                        uint ch = naga_div(eh, 4u) + _e212;
                        float _e215 = a0_.x;
                        metal::float4 _e220 = xs.inner[0u + cl];
                        metal::float4 _e226 = xs.inner[0u + ch];
                        a0_.x = _e215 + (metal::dot(lo, _e220) + metal::dot(hi, _e226));
                        float _e231 = a0_.y;
                        metal::float4 _e236 = xs.inner[64u + cl];
                        metal::float4 _e242 = xs.inner[64u + ch];
                        a0_.y = _e231 + (metal::dot(lo, _e236) + metal::dot(hi, _e242));
                        float _e247 = a0_.z;
                        metal::float4 _e252 = xs.inner[128u + cl];
                        metal::float4 _e258 = xs.inner[128u + ch];
                        a0_.z = _e247 + (metal::dot(lo, _e252) + metal::dot(hi, _e258));
                        float _e263 = a0_.w;
                        metal::float4 _e268 = xs.inner[192u + cl];
                        metal::float4 _e274 = xs.inner[192u + ch];
                        a0_.w = _e263 + (metal::dot(lo, _e268) + metal::dot(hi, _e274));
                        float _e279 = a1_.x;
                        metal::float4 _e284 = xs.inner[256u + cl];
                        metal::float4 _e290 = xs.inner[256u + ch];
                        a1_.x = _e279 + (metal::dot(lo, _e284) + metal::dot(hi, _e290));
                        float _e295 = a1_.y;
                        metal::float4 _e300 = xs.inner[320u + cl];
                        metal::float4 _e306 = xs.inner[320u + ch];
                        a1_.y = _e295 + (metal::dot(lo, _e300) + metal::dot(hi, _e306));
                        float _e311 = a1_.z;
                        metal::float4 _e316 = xs.inner[384u + cl];
                        metal::float4 _e322 = xs.inner[384u + ch];
                        a1_.z = _e311 + (metal::dot(lo, _e316) + metal::dot(hi, _e322));
                        float _e327 = a1_.w;
                        metal::float4 _e332 = xs.inner[448u + cl];
                        metal::float4 _e338 = xs.inner[448u + ch];
                        a1_.w = _e327 + (metal::dot(lo, _e332) + metal::dot(hi, _e338));
                        float _e343 = a2_.x;
                        metal::float4 _e348 = xs.inner[512u + cl];
                        metal::float4 _e354 = xs.inner[512u + ch];
                        a2_.x = _e343 + (metal::dot(lo, _e348) + metal::dot(hi, _e354));
                        float _e359 = a2_.y;
                        metal::float4 _e364 = xs.inner[576u + cl];
                        metal::float4 _e370 = xs.inner[576u + ch];
                        a2_.y = _e359 + (metal::dot(lo, _e364) + metal::dot(hi, _e370));
                        float _e375 = a2_.z;
                        metal::float4 _e380 = xs.inner[640u + cl];
                        metal::float4 _e386 = xs.inner[640u + ch];
                        a2_.z = _e375 + (metal::dot(lo, _e380) + metal::dot(hi, _e386));
                        float _e391 = a2_.w;
                        metal::float4 _e396 = xs.inner[704u + cl];
                        metal::float4 _e402 = xs.inner[704u + ch];
                        a2_.w = _e391 + (metal::dot(lo, _e396) + metal::dot(hi, _e402));
                        float _e407 = a3_.x;
                        metal::float4 _e412 = xs.inner[768u + cl];
                        metal::float4 _e418 = xs.inner[768u + ch];
                        a3_.x = _e407 + (metal::dot(lo, _e412) + metal::dot(hi, _e418));
                        float _e423 = a3_.y;
                        metal::float4 _e428 = xs.inner[832u + cl];
                        metal::float4 _e434 = xs.inner[832u + ch];
                        a3_.y = _e423 + (metal::dot(lo, _e428) + metal::dot(hi, _e434));
                        float _e439 = a3_.z;
                        metal::float4 _e444 = xs.inner[896u + cl];
                        metal::float4 _e450 = xs.inner[896u + ch];
                        a3_.z = _e439 + (metal::dot(lo, _e444) + metal::dot(hi, _e450));
                        float _e455 = a3_.w;
                        metal::float4 _e460 = xs.inner[960u + cl];
                        metal::float4 _e466 = xs.inner[960u + ch];
                        a3_.w = _e455 + (metal::dot(lo, _e460) + metal::dot(hi, _e466));
                    }
                }
            }
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 _e483 = a0_;
    xs.inner[(li.x * 4u) + 0u] = _e483;
    metal::float4 _e491 = a1_;
    xs.inner[(li.x * 4u) + 1u] = _e491;
    metal::float4 _e499 = a2_;
    xs.inner[(li.x * 4u) + 2u] = _e499;
    metal::float4 _e507 = a3_;
    xs.inner[(li.x * 4u) + 3u] = _e507;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint rr = naga_div(li.x, 4u);
    uint qq = naga_mod(li.x, 4u);
    uint orow = (wg.x * 16u) + rr;
    metal::float4 _e525 = xs.inner[((rr * 4u) * 4u) + qq];
    metal::float4 _e535 = xs.inner[(((rr * 4u) + 1u) * 4u) + qq];
    metal::float4 _e546 = xs.inner[(((rr * 4u) + 2u) * 4u) + qq];
    metal::float4 _e557 = xs.inner[(((rr * 4u) + 3u) * 4u) + qq];
    metal::float4 s_2 = ((_e525 + _e535) + _e546) + _e557;
    uint _e561 = p.rows;
    if (orow < _e561) {
        uint2 loop_bound_3 = uint2(4294967295u);
        bool loop_init_3 = true;
        while(true) {
            if (metal::all(loop_bound_3 == uint2(0u))) { break; }
            loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
            if (!loop_init_3) {
                uint _e608 = k;
                k = _e608 + 1u;
            }
            loop_init_3 = false;
            uint _e565 = k;
            if (_e565 < 4u) {
            } else {
                break;
            }
            {
                uint _e571 = k;
                uint t = (t0_ + (4u * qq)) + _e571;
                uint _e575 = p.tokens;
                if (t < _e575) {
                    uint _e579 = p.y_stride;
                    uint _e583 = p.y_offset;
                    uint _e587 = p.row_base;
                    uint i_2 = (((t * _e579) + _e583) + _e587) + orow;
                    uint _e592 = p.accumulate;
                    if (_e592 == 1u) {
                        float _e599 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        uint _e600 = k;
                        y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e599 + s_2[_e600];
                    } else {
                        uint _e605 = k;
                        y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = s_2[_e605];
                    }
                }
            }
        }
        return;
    } else {
        return;
    }
}
