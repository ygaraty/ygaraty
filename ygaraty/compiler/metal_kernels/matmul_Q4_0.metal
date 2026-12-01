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
typedef float type_3[1];
struct type_4 {
    float inner[512];
};
struct type_8 {
    float inner[8];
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

float deq(
    uint base,
    uint e_1,
    device type_1 const& w,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint b_1 = base + (naga_div(e_1, 32u) * 18u);
    uint j_1 = naga_mod(e_1, 32u);
    uint _e14 = byte_at((b_1 + 2u) + naga_mod(j_1, 16u), w, _buffer_sizes);
    uint q = (_e14 >> (naga_div(j_1, 16u) * 4u)) & 15u;
    float _e22 = half_at(b_1, w, _buffer_sizes);
    return _e22 * (static_cast<float>(q) - 8.0);
}

struct main_Input {
};
kernel void main_(
  metal::uint3 wg [[threadgroup_position_in_grid]]
, metal::uint3 li [[thread_position_in_threadgroup]]
, device type_1 const& w [[buffer(0)]]
, device type_3 const& x [[buffer(1)]]
, device type_3& y [[buffer(2)]]
, constant P& p [[buffer(3)]]
, threadgroup type_4& part
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        part = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    type_8 acc = {};
    uint e = {};
    uint t = {};
    uint t_1 = 0u;
    uint s = 32u;
    uint t_2 = {};
    bool local = {};
    uint row = wg.x + (wg.z * 65535u);
    uint _e9 = p.rows;
    if (row >= _e9) {
        return;
    }
    uint t0_ = wg.y * 8u;
    uint _e17 = p.row_bytes;
    uint base_1 = row * _e17;
    e = li.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e62 = e;
            e = _e62 + 64u;
        }
        loop_init = false;
        uint _e21 = e;
        uint _e24 = p.cols;
        if (_e21 < _e24) {
        } else {
            break;
        }
        {
            uint _e26 = e;
            float _e27 = deq(base_1, _e26, w, _buffer_sizes);
            t = 0u;
            uint2 loop_bound_1 = uint2(4294967295u);
            bool loop_init_1 = true;
            while(true) {
                if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                if (!loop_init_1) {
                    uint _e60 = t;
                    t = _e60 + 1u;
                }
                loop_init_1 = false;
                uint _e30 = t;
                if (_e30 < 8u) {
                } else {
                    break;
                }
                {
                    uint _e33 = t;
                    uint _e37 = p.tokens;
                    if ((t0_ + _e33) < _e37) {
                        uint _e39 = t;
                        float _e41 = acc.inner[_e39];
                        uint _e43 = t;
                        uint _e47 = p.x_stride;
                        uint _e51 = p.x_offset;
                        uint _e53 = e;
                        float _e56 = x[metal::min(unsigned((((t0_ + _e43) * _e47) + _e51) + _e53), (_buffer_sizes.size1 - 0 - 4) / 4)];
                        acc.inner[_e39] = _e41 + (_e27 * _e56);
                    }
                }
            }
        }
    }
    uint2 loop_bound_2 = uint2(4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_2) {
            uint _e81 = t_1;
            t_1 = _e81 + 1u;
        }
        loop_init_2 = false;
        uint _e67 = t_1;
        if (_e67 < 8u) {
        } else {
            break;
        }
        {
            uint _e71 = t_1;
            uint _e77 = t_1;
            float _e79 = acc.inner[_e77];
            part.inner[(_e71 * 64u) + li.x] = _e79;
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_3 = uint2(4294967295u);
    bool loop_init_3 = true;
    while(true) {
        if (metal::all(loop_bound_3 == uint2(0u))) { break; }
        loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
        if (!loop_init_3) {
            uint _e118 = s;
            s = _e118 >> 1u;
        }
        loop_init_3 = false;
        uint _e85 = s;
        if (_e85 > 0u) {
        } else {
            break;
        }
        {
            uint _e89 = s;
            if (li.x < _e89) {
                t_2 = 0u;
                uint2 loop_bound_4 = uint2(4294967295u);
                bool loop_init_4 = true;
                while(true) {
                    if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                    loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                    if (!loop_init_4) {
                        uint _e116 = t_2;
                        t_2 = _e116 + 1u;
                    }
                    loop_init_4 = false;
                    uint _e93 = t_2;
                    if (_e93 < 8u) {
                    } else {
                        break;
                    }
                    {
                        uint _e97 = t_2;
                        float _e103 = part.inner[(_e97 * 64u) + li.x];
                        uint _e105 = t_2;
                        uint _e110 = s;
                        float _e113 = part.inner[((_e105 * 64u) + li.x) + _e110];
                        part.inner[(_e97 * 64u) + li.x] = _e103 + _e113;
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (li.x < 8u) {
        uint _e130 = p.tokens;
        local = (t0_ + li.x) < _e130;
    } else {
        local = false;
    }
    bool _e133 = local;
    if (_e133) {
        uint _e138 = p.y_stride;
        uint _e142 = p.y_offset;
        uint _e146 = p.row_base;
        uint i_1 = ((((t0_ + li.x) * _e138) + _e142) + _e146) + row;
        float v_1 = part.inner[li.x * 64u];
        uint _e157 = p.accumulate;
        if (_e157 == 1u) {
            float _e164 = y[metal::min(unsigned(i_1), (_buffer_sizes.size2 - 0 - 4) / 4)];
            y[metal::min(unsigned(i_1), (_buffer_sizes.size2 - 0 - 4) / 4)] = _e164 + v_1;
            return;
        } else {
            y[metal::min(unsigned(i_1), (_buffer_sizes.size2 - 0 - 4) / 4)] = v_1;
            return;
        }
    } else {
        return;
    }
}
