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
    metal::float4 inner[512];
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
    uint t0_ = 0u;
    metal::float4 acc0_ = {};
    metal::float4 acc1_ = {};
    metal::float4 acc2_ = {};
    metal::float4 acc3_ = {};
    metal::float4 acc4_ = {};
    metal::float4 acc5_ = {};
    metal::float4 acc6_ = {};
    metal::float4 acc7_ = {};
    uint it = {};
    uint j = {};
    uint s = {};
    bool local = {};
    uint r = naga_div(li.x, 16u);
    uint k = naga_mod(li.x, 16u);
    uint row = ((wg.x + (wg.z * 65535u)) * 4u) + r;
    uint _e19 = p.rows;
    uint wrow = (row < _e19) ? row : 0u;
    uint _e24 = p.cols;
    uint items = naga_div(_e24, 64u);
    uint part_i = naga_mod(k, 4u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e1094 = t0_;
            t0_ = _e1094 + 8u;
        }
        loop_init = false;
        uint _e31 = t0_;
        uint _e34 = p.tokens;
        if (_e31 < _e34) {
        } else {
            break;
        }
        {
            uint _e36 = t0_;
            uint _e40 = p.tokens;
            uint _e43 = t0_;
            uint _e49 = p.x_stride;
            uint _e53 = p.x_offset;
            uint xb0_ = naga_div(((_e36 + metal::min(0u, (_e40 - 1u) - _e43)) * _e49) + _e53, 4u);
            acc0_ = metal::float4(0.0);
            uint _e60 = t0_;
            uint _e64 = p.tokens;
            uint _e67 = t0_;
            uint _e73 = p.x_stride;
            uint _e77 = p.x_offset;
            uint xb1_ = naga_div(((_e60 + metal::min(1u, (_e64 - 1u) - _e67)) * _e73) + _e77, 4u);
            acc1_ = metal::float4(0.0);
            uint _e84 = t0_;
            uint _e88 = p.tokens;
            uint _e91 = t0_;
            uint _e97 = p.x_stride;
            uint _e101 = p.x_offset;
            uint xb2_ = naga_div(((_e84 + metal::min(2u, (_e88 - 1u) - _e91)) * _e97) + _e101, 4u);
            acc2_ = metal::float4(0.0);
            uint _e108 = t0_;
            uint _e112 = p.tokens;
            uint _e115 = t0_;
            uint _e121 = p.x_stride;
            uint _e125 = p.x_offset;
            uint xb3_ = naga_div(((_e108 + metal::min(3u, (_e112 - 1u) - _e115)) * _e121) + _e125, 4u);
            acc3_ = metal::float4(0.0);
            uint _e132 = t0_;
            uint _e136 = p.tokens;
            uint _e139 = t0_;
            uint _e145 = p.x_stride;
            uint _e149 = p.x_offset;
            uint xb4_ = naga_div(((_e132 + metal::min(4u, (_e136 - 1u) - _e139)) * _e145) + _e149, 4u);
            acc4_ = metal::float4(0.0);
            uint _e156 = t0_;
            uint _e160 = p.tokens;
            uint _e163 = t0_;
            uint _e169 = p.x_stride;
            uint _e173 = p.x_offset;
            uint xb5_ = naga_div(((_e156 + metal::min(5u, (_e160 - 1u) - _e163)) * _e169) + _e173, 4u);
            acc5_ = metal::float4(0.0);
            uint _e180 = t0_;
            uint _e184 = p.tokens;
            uint _e187 = t0_;
            uint _e193 = p.x_stride;
            uint _e197 = p.x_offset;
            uint xb6_ = naga_div(((_e180 + metal::min(6u, (_e184 - 1u) - _e187)) * _e193) + _e197, 4u);
            acc6_ = metal::float4(0.0);
            uint _e204 = t0_;
            uint _e208 = p.tokens;
            uint _e211 = t0_;
            uint _e217 = p.x_stride;
            uint _e221 = p.x_offset;
            uint xb7_ = naga_div(((_e204 + metal::min(7u, (_e208 - 1u) - _e211)) * _e217) + _e221, 4u);
            acc7_ = metal::float4(0.0);
            it = naga_div(k, 4u);
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e471 = it;
                    it = _e471 + 4u;
                }
                loop_init_1 = false;
                uint _e231 = it;
                if (_e231 < items) {
                } else {
                    break;
                }
                {
                    uint _e233 = it;
                    uint sb = naga_div(_e233, 4u);
                    uint _e236 = it;
                    uint g = naga_mod(_e236, 4u);
                    uint _e241 = p.row_bytes;
                    uint b_1 = (wrow * _e241) + (sb * 272u);
                    uint qa = b_1 + (68u * g);
                    float _e249 = half_at(qa, w, _buffer_sizes);
                    float _e252 = half_at(qa + 34u, w, _buffer_sizes);
                    uint qo = qa + 2u;
                    uint ho = qa + 36u;
                    uint el = 64u * g;
                    uint eh = el + 32u;
                    uint xo = sb * 64u;
                    j = 0u;
                    uint2 loop_bound_2 = uint2(4294967295u);
                    bool loop_init_2 = true;
                    while(true) {
                        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                        if (!loop_init_2) {
                            uint _e469 = j;
                            j = _e469 + 1u;
                        }
                        loop_init_2 = false;
                        uint _e265 = j;
                        if (_e265 < 2u) {
                        } else {
                            break;
                        }
                        {
                            uint _e270 = j;
                            uint i_1 = (part_i * 2u) + _e270;
                            uint _e275 = word_at(qo + (4u * i_1), w, _buffer_sizes);
                            metal::uint4 _e276 = bytes4_(_e275);
                            metal::int4 lv = as_type<metal::int4>(_e276 << metal::uint4(24u)) >> metal::uint4(24u);
                            uint _e287 = word_at(ho + (4u * i_1), w, _buffer_sizes);
                            metal::uint4 _e288 = bytes4_(_e287);
                            metal::int4 hv = as_type<metal::int4>(_e288 << metal::uint4(24u)) >> metal::uint4(24u);
                            metal::float4 lo = _e249 * static_cast<metal::float4>(lv);
                            metal::float4 hi = _e252 * static_cast<metal::float4>(hv);
                            {
                                uint xl = (xb0_ + xo) + naga_div(el, 4u);
                                uint xh = (xb0_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e308 = acc0_;
                                metal::float4 _e312 = x[metal::min(unsigned(xl + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e317 = x[metal::min(unsigned(xh + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc0_ = _e308 + ((lo * _e312) + (hi * _e317));
                            }
                            {
                                uint xl_1 = (xb1_ + xo) + naga_div(el, 4u);
                                uint xh_1 = (xb1_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e329 = acc1_;
                                metal::float4 _e333 = x[metal::min(unsigned(xl_1 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e338 = x[metal::min(unsigned(xh_1 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc1_ = _e329 + ((lo * _e333) + (hi * _e338));
                            }
                            {
                                uint xl_2 = (xb2_ + xo) + naga_div(el, 4u);
                                uint xh_2 = (xb2_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e350 = acc2_;
                                metal::float4 _e354 = x[metal::min(unsigned(xl_2 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e359 = x[metal::min(unsigned(xh_2 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc2_ = _e350 + ((lo * _e354) + (hi * _e359));
                            }
                            {
                                uint xl_3 = (xb3_ + xo) + naga_div(el, 4u);
                                uint xh_3 = (xb3_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e371 = acc3_;
                                metal::float4 _e375 = x[metal::min(unsigned(xl_3 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e380 = x[metal::min(unsigned(xh_3 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc3_ = _e371 + ((lo * _e375) + (hi * _e380));
                            }
                            {
                                uint xl_4 = (xb4_ + xo) + naga_div(el, 4u);
                                uint xh_4 = (xb4_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e392 = acc4_;
                                metal::float4 _e396 = x[metal::min(unsigned(xl_4 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e401 = x[metal::min(unsigned(xh_4 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc4_ = _e392 + ((lo * _e396) + (hi * _e401));
                            }
                            {
                                uint xl_5 = (xb5_ + xo) + naga_div(el, 4u);
                                uint xh_5 = (xb5_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e413 = acc5_;
                                metal::float4 _e417 = x[metal::min(unsigned(xl_5 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e422 = x[metal::min(unsigned(xh_5 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc5_ = _e413 + ((lo * _e417) + (hi * _e422));
                            }
                            {
                                uint xl_6 = (xb6_ + xo) + naga_div(el, 4u);
                                uint xh_6 = (xb6_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e434 = acc6_;
                                metal::float4 _e438 = x[metal::min(unsigned(xl_6 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e443 = x[metal::min(unsigned(xh_6 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc6_ = _e434 + ((lo * _e438) + (hi * _e443));
                            }
                            {
                                uint xl_7 = (xb7_ + xo) + naga_div(el, 4u);
                                uint xh_7 = (xb7_ + xo) + naga_div(eh, 4u);
                                metal::float4 _e455 = acc7_;
                                metal::float4 _e459 = x[metal::min(unsigned(xl_7 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                metal::float4 _e464 = x[metal::min(unsigned(xh_7 + i_1), (_buffer_sizes.size1 - 0 - 16) / 16)];
                                acc7_ = _e455 + ((lo * _e459) + (hi * _e464));
                            }
                        }
                    }
                }
            }
            metal::float4 _e479 = acc0_;
            part.inner[0u + li.x] = _e479;
            metal::float4 _e485 = acc1_;
            part.inner[64u + li.x] = _e485;
            metal::float4 _e491 = acc2_;
            part.inner[128u + li.x] = _e491;
            metal::float4 _e497 = acc3_;
            part.inner[192u + li.x] = _e497;
            metal::float4 _e503 = acc4_;
            part.inner[256u + li.x] = _e503;
            metal::float4 _e509 = acc5_;
            part.inner[320u + li.x] = _e509;
            metal::float4 _e515 = acc6_;
            part.inner[384u + li.x] = _e515;
            metal::float4 _e521 = acc7_;
            part.inner[448u + li.x] = _e521;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            s = 8u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e649 = s;
                    s = _e649 >> 1u;
                }
                loop_init_3 = false;
                uint _e524 = s;
                if (_e524 > 0u) {
                } else {
                    break;
                }
                {
                    uint _e527 = s;
                    if (k < _e527) {
                        metal::float4 _e534 = part.inner[0u + li.x];
                        uint _e539 = s;
                        metal::float4 _e542 = part.inner[(0u + li.x) + _e539];
                        part.inner[0u + li.x] = _e534 + _e542;
                        metal::float4 _e549 = part.inner[64u + li.x];
                        uint _e554 = s;
                        metal::float4 _e557 = part.inner[(64u + li.x) + _e554];
                        part.inner[64u + li.x] = _e549 + _e557;
                        metal::float4 _e564 = part.inner[128u + li.x];
                        uint _e569 = s;
                        metal::float4 _e572 = part.inner[(128u + li.x) + _e569];
                        part.inner[128u + li.x] = _e564 + _e572;
                        metal::float4 _e579 = part.inner[192u + li.x];
                        uint _e584 = s;
                        metal::float4 _e587 = part.inner[(192u + li.x) + _e584];
                        part.inner[192u + li.x] = _e579 + _e587;
                        metal::float4 _e594 = part.inner[256u + li.x];
                        uint _e599 = s;
                        metal::float4 _e602 = part.inner[(256u + li.x) + _e599];
                        part.inner[256u + li.x] = _e594 + _e602;
                        metal::float4 _e609 = part.inner[320u + li.x];
                        uint _e614 = s;
                        metal::float4 _e617 = part.inner[(320u + li.x) + _e614];
                        part.inner[320u + li.x] = _e609 + _e617;
                        metal::float4 _e624 = part.inner[384u + li.x];
                        uint _e629 = s;
                        metal::float4 _e632 = part.inner[(384u + li.x) + _e629];
                        part.inner[384u + li.x] = _e624 + _e632;
                        metal::float4 _e639 = part.inner[448u + li.x];
                        uint _e644 = s;
                        metal::float4 _e647 = part.inner[(448u + li.x) + _e644];
                        part.inner[448u + li.x] = _e639 + _e647;
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            uint _e654 = p.rows;
            if (row < _e654) {
                local = k == 0u;
            } else {
                local = false;
            }
            bool _e661 = local;
            if (_e661) {
                uint _e662 = t0_;
                uint _e667 = p.tokens;
                if ((_e662 + 0u) < _e667) {
                    uint _e669 = t0_;
                    uint _e674 = p.y_stride;
                    uint _e678 = p.y_offset;
                    uint _e682 = p.row_base;
                    uint i_2 = ((((_e669 + 0u) * _e674) + _e678) + _e682) + row;
                    uint _e687 = p.accumulate;
                    if (_e687 == 1u) {
                        float _e694 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e700 = part.inner[0u + li.x];
                        y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e694 + metal::dot(_e700, metal::float4(1.0));
                    } else {
                        metal::float4 _e712 = part.inner[0u + li.x];
                        y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e712, metal::float4(1.0));
                    }
                }
                uint _e716 = t0_;
                uint _e721 = p.tokens;
                if ((_e716 + 1u) < _e721) {
                    uint _e723 = t0_;
                    uint _e728 = p.y_stride;
                    uint _e732 = p.y_offset;
                    uint _e736 = p.row_base;
                    uint i_3 = ((((_e723 + 1u) * _e728) + _e732) + _e736) + row;
                    uint _e741 = p.accumulate;
                    if (_e741 == 1u) {
                        float _e748 = y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e754 = part.inner[64u + li.x];
                        y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e748 + metal::dot(_e754, metal::float4(1.0));
                    } else {
                        metal::float4 _e766 = part.inner[64u + li.x];
                        y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e766, metal::float4(1.0));
                    }
                }
                uint _e770 = t0_;
                uint _e775 = p.tokens;
                if ((_e770 + 2u) < _e775) {
                    uint _e777 = t0_;
                    uint _e782 = p.y_stride;
                    uint _e786 = p.y_offset;
                    uint _e790 = p.row_base;
                    uint i_4 = ((((_e777 + 2u) * _e782) + _e786) + _e790) + row;
                    uint _e795 = p.accumulate;
                    if (_e795 == 1u) {
                        float _e802 = y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e808 = part.inner[128u + li.x];
                        y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e802 + metal::dot(_e808, metal::float4(1.0));
                    } else {
                        metal::float4 _e820 = part.inner[128u + li.x];
                        y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e820, metal::float4(1.0));
                    }
                }
                uint _e824 = t0_;
                uint _e829 = p.tokens;
                if ((_e824 + 3u) < _e829) {
                    uint _e831 = t0_;
                    uint _e836 = p.y_stride;
                    uint _e840 = p.y_offset;
                    uint _e844 = p.row_base;
                    uint i_5 = ((((_e831 + 3u) * _e836) + _e840) + _e844) + row;
                    uint _e849 = p.accumulate;
                    if (_e849 == 1u) {
                        float _e856 = y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e862 = part.inner[192u + li.x];
                        y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e856 + metal::dot(_e862, metal::float4(1.0));
                    } else {
                        metal::float4 _e874 = part.inner[192u + li.x];
                        y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e874, metal::float4(1.0));
                    }
                }
                uint _e878 = t0_;
                uint _e883 = p.tokens;
                if ((_e878 + 4u) < _e883) {
                    uint _e885 = t0_;
                    uint _e890 = p.y_stride;
                    uint _e894 = p.y_offset;
                    uint _e898 = p.row_base;
                    uint i_6 = ((((_e885 + 4u) * _e890) + _e894) + _e898) + row;
                    uint _e903 = p.accumulate;
                    if (_e903 == 1u) {
                        float _e910 = y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e916 = part.inner[256u + li.x];
                        y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e910 + metal::dot(_e916, metal::float4(1.0));
                    } else {
                        metal::float4 _e928 = part.inner[256u + li.x];
                        y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e928, metal::float4(1.0));
                    }
                }
                uint _e932 = t0_;
                uint _e937 = p.tokens;
                if ((_e932 + 5u) < _e937) {
                    uint _e939 = t0_;
                    uint _e944 = p.y_stride;
                    uint _e948 = p.y_offset;
                    uint _e952 = p.row_base;
                    uint i_7 = ((((_e939 + 5u) * _e944) + _e948) + _e952) + row;
                    uint _e957 = p.accumulate;
                    if (_e957 == 1u) {
                        float _e964 = y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e970 = part.inner[320u + li.x];
                        y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e964 + metal::dot(_e970, metal::float4(1.0));
                    } else {
                        metal::float4 _e982 = part.inner[320u + li.x];
                        y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e982, metal::float4(1.0));
                    }
                }
                uint _e986 = t0_;
                uint _e991 = p.tokens;
                if ((_e986 + 6u) < _e991) {
                    uint _e993 = t0_;
                    uint _e998 = p.y_stride;
                    uint _e1002 = p.y_offset;
                    uint _e1006 = p.row_base;
                    uint i_8 = ((((_e993 + 6u) * _e998) + _e1002) + _e1006) + row;
                    uint _e1011 = p.accumulate;
                    if (_e1011 == 1u) {
                        float _e1018 = y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e1024 = part.inner[384u + li.x];
                        y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e1018 + metal::dot(_e1024, metal::float4(1.0));
                    } else {
                        metal::float4 _e1036 = part.inner[384u + li.x];
                        y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e1036, metal::float4(1.0));
                    }
                }
                uint _e1040 = t0_;
                uint _e1045 = p.tokens;
                if ((_e1040 + 7u) < _e1045) {
                    uint _e1047 = t0_;
                    uint _e1052 = p.y_stride;
                    uint _e1056 = p.y_offset;
                    uint _e1060 = p.row_base;
                    uint i_9 = ((((_e1047 + 7u) * _e1052) + _e1056) + _e1060) + row;
                    uint _e1065 = p.accumulate;
                    if (_e1065 == 1u) {
                        float _e1072 = y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)];
                        metal::float4 _e1078 = part.inner[448u + li.x];
                        y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e1072 + metal::dot(_e1078, metal::float4(1.0));
                    } else {
                        metal::float4 _e1090 = part.inner[448u + li.x];
                        y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)] = metal::dot(_e1090, metal::float4(1.0));
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    return;
}
