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
    float inner[2048];
};

uint byte_at(
    uint o,
    device type_1 const& w_1,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e5 = w_1[metal::min(unsigned(o >> 2u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    return (_e5 >> ((o & 3u) * 8u)) & 255u;
}

uint word_at(
    uint o_1,
    device type_1 const& w_1,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint s = (o_1 & 3u) * 8u;
    uint i = o_1 >> 2u;
    if (s == 0u) {
        uint _e11 = w_1[metal::min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)];
        return _e11;
    }
    uint _e14 = w_1[metal::min(unsigned(i), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint _e20 = w_1[metal::min(unsigned(i + 1u), (_buffer_sizes.size0 - 0 - 4) / 4)];
    return (_e14 >> s) | (_e20 << (32u - s));
}

metal::uint4 bytes4_(
    uint v_1
) {
    return (metal::uint4(v_1) >> metal::uint4(0u, 8u, 16u, 24u)) & metal::uint4(255u);
}

float half_at(
    uint o_2,
    device type_1 const& w_1,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = byte_at(o_2, w_1, _buffer_sizes);
    uint _e4 = byte_at(o_2 + 1u, w_1, _buffer_sizes);
    return float2(as_type<half2>((_e1 | (_e4 << 8u)))).x;
}

float sbyte_at(
    uint o_3,
    device type_1 const& w_1,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e1 = byte_at(o_3, w_1, _buffer_sizes);
    return static_cast<float>(as_type<int>(_e1 << 24u) >> 24u);
}

metal::float2 scale_min(
    uint b,
    uint j,
    device type_1 const& w_1,
    constant _mslBufferSizes& _buffer_sizes
) {
    if (j < 4u) {
        uint _e5 = byte_at(b + j, w_1, _buffer_sizes);
        uint _e12 = byte_at((b + j) + 4u, w_1, _buffer_sizes);
        return metal::float2(static_cast<float>(_e5 & 63u), static_cast<float>(_e12 & 63u));
    }
    uint _e20 = byte_at((b + j) + 4u, w_1, _buffer_sizes);
    uint _e26 = byte_at((b + j) - 4u, w_1, _buffer_sizes);
    uint s_1 = (_e20 & 15u) | ((_e26 >> 6u) << 4u);
    uint _e35 = byte_at((b + j) + 4u, w_1, _buffer_sizes);
    uint _e39 = byte_at(b + j, w_1, _buffer_sizes);
    uint m = (_e35 >> 4u) | ((_e39 >> 6u) << 4u);
    return metal::float2(static_cast<float>(s_1), static_cast<float>(m));
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 wg [[threadgroup_position_in_grid]]
, metal::uint3 li [[thread_position_in_threadgroup]]
, device type_1 const& w_1 [[buffer(0)]]
, device type_4 const& x [[buffer(1)]]
, device type_5& y [[buffer(2)]]
, constant P& p [[buffer(3)]]
, threadgroup type_8& ws
, threadgroup type_8& xs
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        ws = {};
        xs = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 a0_0_ = metal::float4(0.0);
    metal::float4 sa0_0_ = metal::float4(0.0);
    metal::float4 a0_1_ = metal::float4(0.0);
    metal::float4 sa0_1_ = metal::float4(0.0);
    metal::float4 a1_0_ = metal::float4(0.0);
    metal::float4 sa1_0_ = metal::float4(0.0);
    metal::float4 a1_1_ = metal::float4(0.0);
    metal::float4 sa1_1_ = metal::float4(0.0);
    metal::float4 a2_0_ = metal::float4(0.0);
    metal::float4 sa2_0_ = metal::float4(0.0);
    metal::float4 a2_1_ = metal::float4(0.0);
    metal::float4 sa2_1_ = metal::float4(0.0);
    metal::float4 a3_0_ = metal::float4(0.0);
    metal::float4 sa3_0_ = metal::float4(0.0);
    metal::float4 a3_1_ = metal::float4(0.0);
    metal::float4 sa3_1_ = metal::float4(0.0);
    uint st = 0u;
    uint w = {};
    uint q = {};
    metal::float4 v = {};
    uint k = {};
    uint q_1 = 0u;
    uint q_2 = 0u;
    uint q_3 = 0u;
    uint q_4 = 0u;
    uint q_5 = 0u;
    uint q_6 = 0u;
    uint q_7 = 0u;
    uint q_8 = 0u;
    uint tid = li.x;
    uint r0_ = wg.x * 64u;
    uint t0_ = wg.y * 64u;
    uint tr = naga_mod(tid, 16u);
    uint tc = naga_div(tid, 16u);
    uint dr = naga_div(tid, 2u);
    uint di = naga_mod(tid, 2u) * 4u;
    uint _e22 = p.rows;
    uint drow = metal::min(r0_ + dr, _e22 - 1u);
    uint _e76 = p.cols;
    uint steps = naga_div(_e76, 32u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e518 = st;
            st = _e518 + 1u;
        }
        loop_init = false;
        uint _e81 = st;
        if (_e81 < steps) {
        } else {
            break;
        }
        {
            uint _e83 = st;
            if (naga_mod(_e83, 8u) == 0u) {
                metal::float4 _e88 = sa0_0_;
                metal::float4 _e89 = a0_0_;
                sa0_0_ = _e88 + _e89;
                a0_0_ = metal::float4(0.0);
                metal::float4 _e93 = sa0_1_;
                metal::float4 _e94 = a0_1_;
                sa0_1_ = _e93 + _e94;
                a0_1_ = metal::float4(0.0);
                metal::float4 _e98 = sa1_0_;
                metal::float4 _e99 = a1_0_;
                sa1_0_ = _e98 + _e99;
                a1_0_ = metal::float4(0.0);
                metal::float4 _e103 = sa1_1_;
                metal::float4 _e104 = a1_1_;
                sa1_1_ = _e103 + _e104;
                a1_1_ = metal::float4(0.0);
                metal::float4 _e108 = sa2_0_;
                metal::float4 _e109 = a2_0_;
                sa2_0_ = _e108 + _e109;
                a2_0_ = metal::float4(0.0);
                metal::float4 _e113 = sa2_1_;
                metal::float4 _e114 = a2_1_;
                sa2_1_ = _e113 + _e114;
                a2_1_ = metal::float4(0.0);
                metal::float4 _e118 = sa3_0_;
                metal::float4 _e119 = a3_0_;
                sa3_0_ = _e118 + _e119;
                a3_0_ = metal::float4(0.0);
                metal::float4 _e123 = sa3_1_;
                metal::float4 _e124 = a3_1_;
                sa3_1_ = _e123 + _e124;
                a3_1_ = metal::float4(0.0);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            {
                uint _e130 = p.row_bytes;
                uint _e132 = st;
                uint b_1 = (drow * _e130) + (naga_div(_e132, 8u) * 210u);
                uint _e138 = st;
                uint j_1 = naga_mod(_e138, 8u);
                uint h = naga_div(j_1, 4u);
                float _e145 = half_at(b_1 + 208u, w_1, _buffer_sizes);
                float _e151 = sbyte_at((b_1 + 192u) + (2u * j_1), w_1, _buffer_sizes);
                float s0_ = _e145 * _e151;
                float _e158 = sbyte_at((b_1 + 193u) + (2u * j_1), w_1, _buffer_sizes);
                float s1_ = _e145 * _e158;
                uint qo = (b_1 + (64u * h)) + (32u * naga_mod(j_1, 2u));
                uint ho = (b_1 + 128u) + (32u * h);
                metal::uint4 sh = metal::uint4(naga_div(naga_mod(j_1, 4u), 2u) * 4u);
                metal::uint4 hs = metal::uint4(naga_mod(j_1, 4u) * 2u);
                w = 0u;
                uint2 loop_bound_1 = uint2(4294967295u);
                bool loop_init_1 = true;
                while(true) {
                    if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                    loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                    if (!loop_init_1) {
                        uint _e255 = w;
                        w = _e255 + 1u;
                    }
                    loop_init_1 = false;
                    uint _e187 = w;
                    if (_e187 < 4u) {
                    } else {
                        break;
                    }
                    {
                        uint _e190 = w;
                        uint i_1 = di + _e190;
                        uint _e198 = word_at(qo + (4u * i_1), w_1, _buffer_sizes);
                        metal::uint4 _e199 = bytes4_(_e198);
                        uint _e207 = word_at(ho + (4u * i_1), w_1, _buffer_sizes);
                        metal::uint4 _e208 = bytes4_(_e207);
                        metal::float4 v_2 = ((i_1 >= 4u) ? s1_ : s0_) * (static_cast<metal::float4>(((_e199 >> sh) & metal::uint4(15u)) | (((_e208 >> hs) & metal::uint4(3u)) << metal::uint4(4u))) - metal::float4(32.0));
                        uint k_1 = 4u * i_1;
                        ws.inner[(k_1 * 64u) + dr] = v_2.x;
                        ws.inner[((k_1 + 1u) * 64u) + dr] = v_2.y;
                        ws.inner[((k_1 + 2u) * 64u) + dr] = v_2.z;
                        ws.inner[((k_1 + 3u) * 64u) + dr] = v_2.w;
                    }
                }
            }
            q = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e340 = q;
                    q = _e340 + 1u;
                }
                loop_init_2 = false;
                uint _e259 = q;
                if (_e259 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e262 = q;
                    uint e = tid + (_e262 * 128u);
                    uint t = naga_div(e, 8u);
                    uint c = naga_mod(e, 8u);
                    v = metal::float4(0.0);
                    uint _e276 = p.tokens;
                    if ((t0_ + t) < _e276) {
                        uint _e282 = p.x_stride;
                        uint _e286 = p.x_offset;
                        uint _e290 = st;
                        metal::float4 _e296 = x[metal::min(unsigned((naga_div(((t0_ + t) * _e282) + _e286, 4u) + (_e290 * 8u)) + c), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        v = _e296;
                    }
                    float _e305 = v.x;
                    xs.inner[((4u * c) * 64u) + t] = _e305;
                    float _e316 = v.y;
                    xs.inner[(((4u * c) + 1u) * 64u) + t] = _e316;
                    float _e327 = v.z;
                    xs.inner[(((4u * c) + 2u) * 64u) + t] = _e327;
                    float _e338 = v.w;
                    xs.inner[(((4u * c) + 3u) * 64u) + t] = _e338;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            k = 0u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e515 = k;
                    k = _e515 + 1u;
                }
                loop_init_3 = false;
                uint _e344 = k;
                if (_e344 < 32u) {
                } else {
                    break;
                }
                {
                    uint _e348 = k;
                    float _e357 = ws.inner[((_e348 * 64u) + (tr * 4u)) + 0u];
                    uint _e359 = k;
                    float _e368 = ws.inner[((_e359 * 64u) + (tr * 4u)) + 1u];
                    uint _e370 = k;
                    float _e379 = ws.inner[((_e370 * 64u) + (tr * 4u)) + 2u];
                    uint _e381 = k;
                    float _e390 = ws.inner[((_e381 * 64u) + (tr * 4u)) + 3u];
                    metal::float4 w0_ = metal::float4(_e357, _e368, _e379, _e390);
                    uint _e393 = k;
                    float _e402 = xs.inner[((_e393 * 64u) + (tc * 8u)) + 0u];
                    uint _e404 = k;
                    float _e413 = xs.inner[((_e404 * 64u) + (tc * 8u)) + 1u];
                    uint _e415 = k;
                    float _e424 = xs.inner[((_e415 * 64u) + (tc * 8u)) + 2u];
                    uint _e426 = k;
                    float _e435 = xs.inner[((_e426 * 64u) + (tc * 8u)) + 3u];
                    metal::float4 x0_ = metal::float4(_e402, _e413, _e424, _e435);
                    uint _e438 = k;
                    float _e447 = xs.inner[((_e438 * 64u) + (tc * 8u)) + 4u];
                    uint _e449 = k;
                    float _e458 = xs.inner[((_e449 * 64u) + (tc * 8u)) + 5u];
                    uint _e460 = k;
                    float _e469 = xs.inner[((_e460 * 64u) + (tc * 8u)) + 6u];
                    uint _e471 = k;
                    float _e480 = xs.inner[((_e471 * 64u) + (tc * 8u)) + 7u];
                    metal::float4 x1_ = metal::float4(_e447, _e458, _e469, _e480);
                    metal::float4 _e482 = a0_0_;
                    a0_0_ = _e482 + (w0_.x * x0_);
                    metal::float4 _e486 = a0_1_;
                    a0_1_ = _e486 + (w0_.x * x1_);
                    metal::float4 _e490 = a1_0_;
                    a1_0_ = _e490 + (w0_.y * x0_);
                    metal::float4 _e494 = a1_1_;
                    a1_1_ = _e494 + (w0_.y * x1_);
                    metal::float4 _e498 = a2_0_;
                    a2_0_ = _e498 + (w0_.z * x0_);
                    metal::float4 _e502 = a2_1_;
                    a2_1_ = _e502 + (w0_.z * x1_);
                    metal::float4 _e506 = a3_0_;
                    a3_0_ = _e506 + (w0_.w * x0_);
                    metal::float4 _e510 = a3_1_;
                    a3_1_ = _e510 + (w0_.w * x1_);
                }
            }
        }
    }
    metal::float4 _e520 = sa0_0_;
    metal::float4 _e521 = a0_0_;
    sa0_0_ = _e520 + _e521;
    metal::float4 _e523 = sa0_1_;
    metal::float4 _e524 = a0_1_;
    sa0_1_ = _e523 + _e524;
    metal::float4 _e526 = sa1_0_;
    metal::float4 _e527 = a1_0_;
    sa1_0_ = _e526 + _e527;
    metal::float4 _e529 = sa1_1_;
    metal::float4 _e530 = a1_1_;
    sa1_1_ = _e529 + _e530;
    metal::float4 _e532 = sa2_0_;
    metal::float4 _e533 = a2_0_;
    sa2_0_ = _e532 + _e533;
    metal::float4 _e535 = sa2_1_;
    metal::float4 _e536 = a2_1_;
    sa2_1_ = _e535 + _e536;
    metal::float4 _e538 = sa3_0_;
    metal::float4 _e539 = a3_0_;
    sa3_0_ = _e538 + _e539;
    metal::float4 _e541 = sa3_1_;
    metal::float4 _e542 = a3_1_;
    sa3_1_ = _e541 + _e542;
    {
        uint row = (r0_ + (tr * 4u)) + 0u;
        uint _e551 = p.rows;
        if (row < _e551) {
            uint2 loop_bound_4 = uint2(4294967295u);
            bool loop_init_4 = true;
            while(true) {
                if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                if (!loop_init_4) {
                    uint _e602 = q_1;
                    q_1 = _e602 + 1u;
                }
                loop_init_4 = false;
                uint _e555 = q_1;
                if (_e555 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e563 = q_1;
                    uint t_1 = ((t0_ + (tc * 8u)) + 0u) + _e563;
                    uint _e567 = p.tokens;
                    if (t_1 < _e567) {
                        uint _e571 = p.y_stride;
                        uint _e575 = p.y_offset;
                        uint _e579 = p.row_base;
                        uint i_2 = (((t_1 * _e571) + _e575) + _e579) + row;
                        uint _e584 = p.accumulate;
                        if (_e584 == 1u) {
                            float _e591 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e592 = q_1;
                            float _e594 = sa0_0_[_e592];
                            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e591 + _e594;
                        } else {
                            uint _e598 = q_1;
                            float _e600 = sa0_0_[_e598];
                            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e600;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_1 = (r0_ + (tr * 4u)) + 0u;
        uint _e611 = p.rows;
        if (row_1 < _e611) {
            uint2 loop_bound_5 = uint2(4294967295u);
            bool loop_init_5 = true;
            while(true) {
                if (metal::all(loop_bound_5 == uint2(0u))) { break; }
                loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
                if (!loop_init_5) {
                    uint _e662 = q_2;
                    q_2 = _e662 + 1u;
                }
                loop_init_5 = false;
                uint _e615 = q_2;
                if (_e615 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e623 = q_2;
                    uint t_2 = ((t0_ + (tc * 8u)) + 4u) + _e623;
                    uint _e627 = p.tokens;
                    if (t_2 < _e627) {
                        uint _e631 = p.y_stride;
                        uint _e635 = p.y_offset;
                        uint _e639 = p.row_base;
                        uint i_3 = (((t_2 * _e631) + _e635) + _e639) + row_1;
                        uint _e644 = p.accumulate;
                        if (_e644 == 1u) {
                            float _e651 = y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e652 = q_2;
                            float _e654 = sa0_1_[_e652];
                            y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e651 + _e654;
                        } else {
                            uint _e658 = q_2;
                            float _e660 = sa0_1_[_e658];
                            y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e660;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_2 = (r0_ + (tr * 4u)) + 1u;
        uint _e671 = p.rows;
        if (row_2 < _e671) {
            uint2 loop_bound_6 = uint2(4294967295u);
            bool loop_init_6 = true;
            while(true) {
                if (metal::all(loop_bound_6 == uint2(0u))) { break; }
                loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
                if (!loop_init_6) {
                    uint _e722 = q_3;
                    q_3 = _e722 + 1u;
                }
                loop_init_6 = false;
                uint _e675 = q_3;
                if (_e675 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e683 = q_3;
                    uint t_3 = ((t0_ + (tc * 8u)) + 0u) + _e683;
                    uint _e687 = p.tokens;
                    if (t_3 < _e687) {
                        uint _e691 = p.y_stride;
                        uint _e695 = p.y_offset;
                        uint _e699 = p.row_base;
                        uint i_4 = (((t_3 * _e691) + _e695) + _e699) + row_2;
                        uint _e704 = p.accumulate;
                        if (_e704 == 1u) {
                            float _e711 = y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e712 = q_3;
                            float _e714 = sa1_0_[_e712];
                            y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e711 + _e714;
                        } else {
                            uint _e718 = q_3;
                            float _e720 = sa1_0_[_e718];
                            y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e720;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_3 = (r0_ + (tr * 4u)) + 1u;
        uint _e731 = p.rows;
        if (row_3 < _e731) {
            uint2 loop_bound_7 = uint2(4294967295u);
            bool loop_init_7 = true;
            while(true) {
                if (metal::all(loop_bound_7 == uint2(0u))) { break; }
                loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
                if (!loop_init_7) {
                    uint _e782 = q_4;
                    q_4 = _e782 + 1u;
                }
                loop_init_7 = false;
                uint _e735 = q_4;
                if (_e735 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e743 = q_4;
                    uint t_4 = ((t0_ + (tc * 8u)) + 4u) + _e743;
                    uint _e747 = p.tokens;
                    if (t_4 < _e747) {
                        uint _e751 = p.y_stride;
                        uint _e755 = p.y_offset;
                        uint _e759 = p.row_base;
                        uint i_5 = (((t_4 * _e751) + _e755) + _e759) + row_3;
                        uint _e764 = p.accumulate;
                        if (_e764 == 1u) {
                            float _e771 = y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e772 = q_4;
                            float _e774 = sa1_1_[_e772];
                            y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e771 + _e774;
                        } else {
                            uint _e778 = q_4;
                            float _e780 = sa1_1_[_e778];
                            y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e780;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_4 = (r0_ + (tr * 4u)) + 2u;
        uint _e791 = p.rows;
        if (row_4 < _e791) {
            uint2 loop_bound_8 = uint2(4294967295u);
            bool loop_init_8 = true;
            while(true) {
                if (metal::all(loop_bound_8 == uint2(0u))) { break; }
                loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
                if (!loop_init_8) {
                    uint _e842 = q_5;
                    q_5 = _e842 + 1u;
                }
                loop_init_8 = false;
                uint _e795 = q_5;
                if (_e795 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e803 = q_5;
                    uint t_5 = ((t0_ + (tc * 8u)) + 0u) + _e803;
                    uint _e807 = p.tokens;
                    if (t_5 < _e807) {
                        uint _e811 = p.y_stride;
                        uint _e815 = p.y_offset;
                        uint _e819 = p.row_base;
                        uint i_6 = (((t_5 * _e811) + _e815) + _e819) + row_4;
                        uint _e824 = p.accumulate;
                        if (_e824 == 1u) {
                            float _e831 = y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e832 = q_5;
                            float _e834 = sa2_0_[_e832];
                            y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e831 + _e834;
                        } else {
                            uint _e838 = q_5;
                            float _e840 = sa2_0_[_e838];
                            y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e840;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_5 = (r0_ + (tr * 4u)) + 2u;
        uint _e851 = p.rows;
        if (row_5 < _e851) {
            uint2 loop_bound_9 = uint2(4294967295u);
            bool loop_init_9 = true;
            while(true) {
                if (metal::all(loop_bound_9 == uint2(0u))) { break; }
                loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
                if (!loop_init_9) {
                    uint _e902 = q_6;
                    q_6 = _e902 + 1u;
                }
                loop_init_9 = false;
                uint _e855 = q_6;
                if (_e855 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e863 = q_6;
                    uint t_6 = ((t0_ + (tc * 8u)) + 4u) + _e863;
                    uint _e867 = p.tokens;
                    if (t_6 < _e867) {
                        uint _e871 = p.y_stride;
                        uint _e875 = p.y_offset;
                        uint _e879 = p.row_base;
                        uint i_7 = (((t_6 * _e871) + _e875) + _e879) + row_5;
                        uint _e884 = p.accumulate;
                        if (_e884 == 1u) {
                            float _e891 = y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e892 = q_6;
                            float _e894 = sa2_1_[_e892];
                            y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e891 + _e894;
                        } else {
                            uint _e898 = q_6;
                            float _e900 = sa2_1_[_e898];
                            y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e900;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_6 = (r0_ + (tr * 4u)) + 3u;
        uint _e911 = p.rows;
        if (row_6 < _e911) {
            uint2 loop_bound_10 = uint2(4294967295u);
            bool loop_init_10 = true;
            while(true) {
                if (metal::all(loop_bound_10 == uint2(0u))) { break; }
                loop_bound_10 -= uint2(loop_bound_10.y == 0u, 1u);
                if (!loop_init_10) {
                    uint _e962 = q_7;
                    q_7 = _e962 + 1u;
                }
                loop_init_10 = false;
                uint _e915 = q_7;
                if (_e915 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e923 = q_7;
                    uint t_7 = ((t0_ + (tc * 8u)) + 0u) + _e923;
                    uint _e927 = p.tokens;
                    if (t_7 < _e927) {
                        uint _e931 = p.y_stride;
                        uint _e935 = p.y_offset;
                        uint _e939 = p.row_base;
                        uint i_8 = (((t_7 * _e931) + _e935) + _e939) + row_6;
                        uint _e944 = p.accumulate;
                        if (_e944 == 1u) {
                            float _e951 = y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e952 = q_7;
                            float _e954 = sa3_0_[_e952];
                            y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e951 + _e954;
                        } else {
                            uint _e958 = q_7;
                            float _e960 = sa3_0_[_e958];
                            y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e960;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_7 = (r0_ + (tr * 4u)) + 3u;
        uint _e971 = p.rows;
        if (row_7 < _e971) {
            uint2 loop_bound_11 = uint2(4294967295u);
            bool loop_init_11 = true;
            while(true) {
                if (metal::all(loop_bound_11 == uint2(0u))) { break; }
                loop_bound_11 -= uint2(loop_bound_11.y == 0u, 1u);
                if (!loop_init_11) {
                    uint _e1022 = q_8;
                    q_8 = _e1022 + 1u;
                }
                loop_init_11 = false;
                uint _e975 = q_8;
                if (_e975 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e983 = q_8;
                    uint t_8 = ((t0_ + (tc * 8u)) + 4u) + _e983;
                    uint _e987 = p.tokens;
                    if (t_8 < _e987) {
                        uint _e991 = p.y_stride;
                        uint _e995 = p.y_offset;
                        uint _e999 = p.row_base;
                        uint i_9 = (((t_8 * _e991) + _e995) + _e999) + row_7;
                        uint _e1004 = p.accumulate;
                        if (_e1004 == 1u) {
                            float _e1011 = y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e1012 = q_8;
                            float _e1014 = sa3_1_[_e1012];
                            y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e1011 + _e1014;
                        } else {
                            uint _e1018 = q_8;
                            float _e1020 = sa3_1_[_e1018];
                            y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e1020;
                        }
                    }
                }
            }
            return;
        } else {
            return;
        }
    }
}
