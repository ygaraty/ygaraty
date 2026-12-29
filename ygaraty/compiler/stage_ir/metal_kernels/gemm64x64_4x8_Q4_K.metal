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
            uint _e480 = st;
            st = _e480 + 1u;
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
                uint b_1 = (drow * _e130) + (naga_div(_e132, 8u) * 144u);
                uint _e138 = st;
                uint j_1 = naga_mod(_e138, 8u);
                metal::float2 _e143 = scale_min(b_1 + 4u, j_1, w_1, _buffer_sizes);
                float _e144 = half_at(b_1, w_1, _buffer_sizes);
                float s_2 = _e144 * _e143.x;
                float _e149 = half_at(b_1 + 2u, w_1, _buffer_sizes);
                float m_1 = _e149 * _e143.y;
                uint qo = (b_1 + 16u) + (32u * naga_div(j_1, 2u));
                metal::uint4 sh = metal::uint4(4u * naga_mod(j_1, 2u));
                w = 0u;
                uint2 loop_bound_1 = uint2(4294967295u);
                bool loop_init_1 = true;
                while(true) {
                    if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                    loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                    if (!loop_init_1) {
                        uint _e217 = w;
                        w = _e217 + 1u;
                    }
                    loop_init_1 = false;
                    uint _e166 = w;
                    if (_e166 < 4u) {
                    } else {
                        break;
                    }
                    {
                        uint _e169 = w;
                        uint i_1 = di + _e169;
                        uint _e174 = word_at(qo + (4u * i_1), w_1, _buffer_sizes);
                        metal::uint4 _e175 = bytes4_(_e174);
                        metal::float4 v_2 = (s_2 * static_cast<metal::float4>((_e175 >> sh) & metal::uint4(15u))) - metal::float4(m_1);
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
                    uint _e302 = q;
                    q = _e302 + 1u;
                }
                loop_init_2 = false;
                uint _e221 = q;
                if (_e221 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e224 = q;
                    uint e = tid + (_e224 * 128u);
                    uint t = naga_div(e, 8u);
                    uint c = naga_mod(e, 8u);
                    v = metal::float4(0.0);
                    uint _e238 = p.tokens;
                    if ((t0_ + t) < _e238) {
                        uint _e244 = p.x_stride;
                        uint _e248 = p.x_offset;
                        uint _e252 = st;
                        metal::float4 _e258 = x[metal::min(unsigned((naga_div(((t0_ + t) * _e244) + _e248, 4u) + (_e252 * 8u)) + c), (_buffer_sizes.size1 - 0 - 16) / 16)];
                        v = _e258;
                    }
                    float _e267 = v.x;
                    xs.inner[((4u * c) * 64u) + t] = _e267;
                    float _e278 = v.y;
                    xs.inner[(((4u * c) + 1u) * 64u) + t] = _e278;
                    float _e289 = v.z;
                    xs.inner[(((4u * c) + 2u) * 64u) + t] = _e289;
                    float _e300 = v.w;
                    xs.inner[(((4u * c) + 3u) * 64u) + t] = _e300;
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
                    uint _e477 = k;
                    k = _e477 + 1u;
                }
                loop_init_3 = false;
                uint _e306 = k;
                if (_e306 < 32u) {
                } else {
                    break;
                }
                {
                    uint _e310 = k;
                    float _e319 = ws.inner[((_e310 * 64u) + (tr * 4u)) + 0u];
                    uint _e321 = k;
                    float _e330 = ws.inner[((_e321 * 64u) + (tr * 4u)) + 1u];
                    uint _e332 = k;
                    float _e341 = ws.inner[((_e332 * 64u) + (tr * 4u)) + 2u];
                    uint _e343 = k;
                    float _e352 = ws.inner[((_e343 * 64u) + (tr * 4u)) + 3u];
                    metal::float4 w0_ = metal::float4(_e319, _e330, _e341, _e352);
                    uint _e355 = k;
                    float _e364 = xs.inner[((_e355 * 64u) + (tc * 8u)) + 0u];
                    uint _e366 = k;
                    float _e375 = xs.inner[((_e366 * 64u) + (tc * 8u)) + 1u];
                    uint _e377 = k;
                    float _e386 = xs.inner[((_e377 * 64u) + (tc * 8u)) + 2u];
                    uint _e388 = k;
                    float _e397 = xs.inner[((_e388 * 64u) + (tc * 8u)) + 3u];
                    metal::float4 x0_ = metal::float4(_e364, _e375, _e386, _e397);
                    uint _e400 = k;
                    float _e409 = xs.inner[((_e400 * 64u) + (tc * 8u)) + 4u];
                    uint _e411 = k;
                    float _e420 = xs.inner[((_e411 * 64u) + (tc * 8u)) + 5u];
                    uint _e422 = k;
                    float _e431 = xs.inner[((_e422 * 64u) + (tc * 8u)) + 6u];
                    uint _e433 = k;
                    float _e442 = xs.inner[((_e433 * 64u) + (tc * 8u)) + 7u];
                    metal::float4 x1_ = metal::float4(_e409, _e420, _e431, _e442);
                    metal::float4 _e444 = a0_0_;
                    a0_0_ = _e444 + (w0_.x * x0_);
                    metal::float4 _e448 = a0_1_;
                    a0_1_ = _e448 + (w0_.x * x1_);
                    metal::float4 _e452 = a1_0_;
                    a1_0_ = _e452 + (w0_.y * x0_);
                    metal::float4 _e456 = a1_1_;
                    a1_1_ = _e456 + (w0_.y * x1_);
                    metal::float4 _e460 = a2_0_;
                    a2_0_ = _e460 + (w0_.z * x0_);
                    metal::float4 _e464 = a2_1_;
                    a2_1_ = _e464 + (w0_.z * x1_);
                    metal::float4 _e468 = a3_0_;
                    a3_0_ = _e468 + (w0_.w * x0_);
                    metal::float4 _e472 = a3_1_;
                    a3_1_ = _e472 + (w0_.w * x1_);
                }
            }
        }
    }
    metal::float4 _e482 = sa0_0_;
    metal::float4 _e483 = a0_0_;
    sa0_0_ = _e482 + _e483;
    metal::float4 _e485 = sa0_1_;
    metal::float4 _e486 = a0_1_;
    sa0_1_ = _e485 + _e486;
    metal::float4 _e488 = sa1_0_;
    metal::float4 _e489 = a1_0_;
    sa1_0_ = _e488 + _e489;
    metal::float4 _e491 = sa1_1_;
    metal::float4 _e492 = a1_1_;
    sa1_1_ = _e491 + _e492;
    metal::float4 _e494 = sa2_0_;
    metal::float4 _e495 = a2_0_;
    sa2_0_ = _e494 + _e495;
    metal::float4 _e497 = sa2_1_;
    metal::float4 _e498 = a2_1_;
    sa2_1_ = _e497 + _e498;
    metal::float4 _e500 = sa3_0_;
    metal::float4 _e501 = a3_0_;
    sa3_0_ = _e500 + _e501;
    metal::float4 _e503 = sa3_1_;
    metal::float4 _e504 = a3_1_;
    sa3_1_ = _e503 + _e504;
    {
        uint row = (r0_ + (tr * 4u)) + 0u;
        uint _e513 = p.rows;
        if (row < _e513) {
            uint2 loop_bound_4 = uint2(4294967295u);
            bool loop_init_4 = true;
            while(true) {
                if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                if (!loop_init_4) {
                    uint _e564 = q_1;
                    q_1 = _e564 + 1u;
                }
                loop_init_4 = false;
                uint _e517 = q_1;
                if (_e517 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e525 = q_1;
                    uint t_1 = ((t0_ + (tc * 8u)) + 0u) + _e525;
                    uint _e529 = p.tokens;
                    if (t_1 < _e529) {
                        uint _e533 = p.y_stride;
                        uint _e537 = p.y_offset;
                        uint _e541 = p.row_base;
                        uint i_2 = (((t_1 * _e533) + _e537) + _e541) + row;
                        uint _e546 = p.accumulate;
                        if (_e546 == 1u) {
                            float _e553 = y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e554 = q_1;
                            float _e556 = sa0_0_[_e554];
                            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e553 + _e556;
                        } else {
                            uint _e560 = q_1;
                            float _e562 = sa0_0_[_e560];
                            y[metal::min(unsigned(i_2), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e562;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_1 = (r0_ + (tr * 4u)) + 0u;
        uint _e573 = p.rows;
        if (row_1 < _e573) {
            uint2 loop_bound_5 = uint2(4294967295u);
            bool loop_init_5 = true;
            while(true) {
                if (metal::all(loop_bound_5 == uint2(0u))) { break; }
                loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
                if (!loop_init_5) {
                    uint _e624 = q_2;
                    q_2 = _e624 + 1u;
                }
                loop_init_5 = false;
                uint _e577 = q_2;
                if (_e577 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e585 = q_2;
                    uint t_2 = ((t0_ + (tc * 8u)) + 4u) + _e585;
                    uint _e589 = p.tokens;
                    if (t_2 < _e589) {
                        uint _e593 = p.y_stride;
                        uint _e597 = p.y_offset;
                        uint _e601 = p.row_base;
                        uint i_3 = (((t_2 * _e593) + _e597) + _e601) + row_1;
                        uint _e606 = p.accumulate;
                        if (_e606 == 1u) {
                            float _e613 = y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e614 = q_2;
                            float _e616 = sa0_1_[_e614];
                            y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e613 + _e616;
                        } else {
                            uint _e620 = q_2;
                            float _e622 = sa0_1_[_e620];
                            y[metal::min(unsigned(i_3), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e622;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_2 = (r0_ + (tr * 4u)) + 1u;
        uint _e633 = p.rows;
        if (row_2 < _e633) {
            uint2 loop_bound_6 = uint2(4294967295u);
            bool loop_init_6 = true;
            while(true) {
                if (metal::all(loop_bound_6 == uint2(0u))) { break; }
                loop_bound_6 -= uint2(loop_bound_6.y == 0u, 1u);
                if (!loop_init_6) {
                    uint _e684 = q_3;
                    q_3 = _e684 + 1u;
                }
                loop_init_6 = false;
                uint _e637 = q_3;
                if (_e637 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e645 = q_3;
                    uint t_3 = ((t0_ + (tc * 8u)) + 0u) + _e645;
                    uint _e649 = p.tokens;
                    if (t_3 < _e649) {
                        uint _e653 = p.y_stride;
                        uint _e657 = p.y_offset;
                        uint _e661 = p.row_base;
                        uint i_4 = (((t_3 * _e653) + _e657) + _e661) + row_2;
                        uint _e666 = p.accumulate;
                        if (_e666 == 1u) {
                            float _e673 = y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e674 = q_3;
                            float _e676 = sa1_0_[_e674];
                            y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e673 + _e676;
                        } else {
                            uint _e680 = q_3;
                            float _e682 = sa1_0_[_e680];
                            y[metal::min(unsigned(i_4), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e682;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_3 = (r0_ + (tr * 4u)) + 1u;
        uint _e693 = p.rows;
        if (row_3 < _e693) {
            uint2 loop_bound_7 = uint2(4294967295u);
            bool loop_init_7 = true;
            while(true) {
                if (metal::all(loop_bound_7 == uint2(0u))) { break; }
                loop_bound_7 -= uint2(loop_bound_7.y == 0u, 1u);
                if (!loop_init_7) {
                    uint _e744 = q_4;
                    q_4 = _e744 + 1u;
                }
                loop_init_7 = false;
                uint _e697 = q_4;
                if (_e697 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e705 = q_4;
                    uint t_4 = ((t0_ + (tc * 8u)) + 4u) + _e705;
                    uint _e709 = p.tokens;
                    if (t_4 < _e709) {
                        uint _e713 = p.y_stride;
                        uint _e717 = p.y_offset;
                        uint _e721 = p.row_base;
                        uint i_5 = (((t_4 * _e713) + _e717) + _e721) + row_3;
                        uint _e726 = p.accumulate;
                        if (_e726 == 1u) {
                            float _e733 = y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e734 = q_4;
                            float _e736 = sa1_1_[_e734];
                            y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e733 + _e736;
                        } else {
                            uint _e740 = q_4;
                            float _e742 = sa1_1_[_e740];
                            y[metal::min(unsigned(i_5), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e742;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_4 = (r0_ + (tr * 4u)) + 2u;
        uint _e753 = p.rows;
        if (row_4 < _e753) {
            uint2 loop_bound_8 = uint2(4294967295u);
            bool loop_init_8 = true;
            while(true) {
                if (metal::all(loop_bound_8 == uint2(0u))) { break; }
                loop_bound_8 -= uint2(loop_bound_8.y == 0u, 1u);
                if (!loop_init_8) {
                    uint _e804 = q_5;
                    q_5 = _e804 + 1u;
                }
                loop_init_8 = false;
                uint _e757 = q_5;
                if (_e757 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e765 = q_5;
                    uint t_5 = ((t0_ + (tc * 8u)) + 0u) + _e765;
                    uint _e769 = p.tokens;
                    if (t_5 < _e769) {
                        uint _e773 = p.y_stride;
                        uint _e777 = p.y_offset;
                        uint _e781 = p.row_base;
                        uint i_6 = (((t_5 * _e773) + _e777) + _e781) + row_4;
                        uint _e786 = p.accumulate;
                        if (_e786 == 1u) {
                            float _e793 = y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e794 = q_5;
                            float _e796 = sa2_0_[_e794];
                            y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e793 + _e796;
                        } else {
                            uint _e800 = q_5;
                            float _e802 = sa2_0_[_e800];
                            y[metal::min(unsigned(i_6), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e802;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_5 = (r0_ + (tr * 4u)) + 2u;
        uint _e813 = p.rows;
        if (row_5 < _e813) {
            uint2 loop_bound_9 = uint2(4294967295u);
            bool loop_init_9 = true;
            while(true) {
                if (metal::all(loop_bound_9 == uint2(0u))) { break; }
                loop_bound_9 -= uint2(loop_bound_9.y == 0u, 1u);
                if (!loop_init_9) {
                    uint _e864 = q_6;
                    q_6 = _e864 + 1u;
                }
                loop_init_9 = false;
                uint _e817 = q_6;
                if (_e817 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e825 = q_6;
                    uint t_6 = ((t0_ + (tc * 8u)) + 4u) + _e825;
                    uint _e829 = p.tokens;
                    if (t_6 < _e829) {
                        uint _e833 = p.y_stride;
                        uint _e837 = p.y_offset;
                        uint _e841 = p.row_base;
                        uint i_7 = (((t_6 * _e833) + _e837) + _e841) + row_5;
                        uint _e846 = p.accumulate;
                        if (_e846 == 1u) {
                            float _e853 = y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e854 = q_6;
                            float _e856 = sa2_1_[_e854];
                            y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e853 + _e856;
                        } else {
                            uint _e860 = q_6;
                            float _e862 = sa2_1_[_e860];
                            y[metal::min(unsigned(i_7), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e862;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_6 = (r0_ + (tr * 4u)) + 3u;
        uint _e873 = p.rows;
        if (row_6 < _e873) {
            uint2 loop_bound_10 = uint2(4294967295u);
            bool loop_init_10 = true;
            while(true) {
                if (metal::all(loop_bound_10 == uint2(0u))) { break; }
                loop_bound_10 -= uint2(loop_bound_10.y == 0u, 1u);
                if (!loop_init_10) {
                    uint _e924 = q_7;
                    q_7 = _e924 + 1u;
                }
                loop_init_10 = false;
                uint _e877 = q_7;
                if (_e877 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e885 = q_7;
                    uint t_7 = ((t0_ + (tc * 8u)) + 0u) + _e885;
                    uint _e889 = p.tokens;
                    if (t_7 < _e889) {
                        uint _e893 = p.y_stride;
                        uint _e897 = p.y_offset;
                        uint _e901 = p.row_base;
                        uint i_8 = (((t_7 * _e893) + _e897) + _e901) + row_6;
                        uint _e906 = p.accumulate;
                        if (_e906 == 1u) {
                            float _e913 = y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e914 = q_7;
                            float _e916 = sa3_0_[_e914];
                            y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e913 + _e916;
                        } else {
                            uint _e920 = q_7;
                            float _e922 = sa3_0_[_e920];
                            y[metal::min(unsigned(i_8), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e922;
                        }
                    }
                }
            }
        }
    }
    {
        uint row_7 = (r0_ + (tr * 4u)) + 3u;
        uint _e933 = p.rows;
        if (row_7 < _e933) {
            uint2 loop_bound_11 = uint2(4294967295u);
            bool loop_init_11 = true;
            while(true) {
                if (metal::all(loop_bound_11 == uint2(0u))) { break; }
                loop_bound_11 -= uint2(loop_bound_11.y == 0u, 1u);
                if (!loop_init_11) {
                    uint _e984 = q_8;
                    q_8 = _e984 + 1u;
                }
                loop_init_11 = false;
                uint _e937 = q_8;
                if (_e937 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e945 = q_8;
                    uint t_8 = ((t0_ + (tc * 8u)) + 4u) + _e945;
                    uint _e949 = p.tokens;
                    if (t_8 < _e949) {
                        uint _e953 = p.y_stride;
                        uint _e957 = p.y_offset;
                        uint _e961 = p.row_base;
                        uint i_9 = (((t_8 * _e953) + _e957) + _e961) + row_7;
                        uint _e966 = p.accumulate;
                        if (_e966 == 1u) {
                            float _e973 = y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)];
                            uint _e974 = q_8;
                            float _e976 = sa3_1_[_e974];
                            y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e973 + _e976;
                        } else {
                            uint _e980 = q_8;
                            float _e982 = sa3_1_[_e980];
                            y[metal::min(unsigned(i_9), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e982;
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
