// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
    uint size3;
    uint size4;
};

struct P {
    uint tokens;
    uint position;
    uint splits;
    uint capacity;
};
typedef metal::float4 type_3[1];
typedef metal::uint2 type_5[1];
typedef uint type_6[1];
typedef float type_7[1];
typedef metal::float2 type_9[1];
struct type_10 {
    metal::float4 inner[256];
};
struct type_11 {
    float inner[1024];
};
struct type_12 {
    float inner[256];
};

uint f16_bits(
    float v
) {
    bool local = {};
    bool local_1 = {};
    uint b = as_type<uint>(v);
    uint sign = (b >> 16u) & 32768u;
    uint a = b & 2147483647u;
    if (a >= 2139095040u) {
        return (sign | 31744u) | ((a > 2139095040u) ? 512u : 0u);
    }
    if (a >= 1199566848u) {
        return sign | 31744u;
    }
    if (a < 947912704u) {
        if (a < 855638016u) {
            return sign;
        }
        uint shift = 126u - (a >> 23u);
        uint m_1 = (a & 8388607u) | 8388608u;
        uint q_1 = m_1 >> shift;
        uint rem = m_1 & ((1u << shift) - 1u);
        uint half_ = 1u << (shift - 1u);
        if (!((rem > half_))) {
            if (rem == half_) {
                local_1 = (q_1 & 1u) == 1u;
            } else {
                local_1 = false;
            }
            bool _e58 = local_1;
            local = _e58;
        } else {
            local = true;
        }
        bool _e60 = local;
        return sign | (q_1 + (_e60 ? 1u : 0u));
    }
    return sign | ((((a + 4095u) + ((a >> 13u) & 1u)) - 939524096u) >> 13u);
}

float f16_value(
    uint h_1
) {
    uint s = (h_1 & 32768u) << 16u;
    uint e_1 = (h_1 >> 10u) & 31u;
    uint m_2 = h_1 & 1023u;
    if (e_1 == 0u) {
        return as_type<float>(s | as_type<uint>(static_cast<float>(m_2) * 0.000000059604645));
    }
    if (e_1 == 31u) {
        return as_type<float>((s | 2139095040u) | (m_2 << 13u));
    }
    return as_type<float>((s | ((e_1 + 112u) << 23u)) | (m_2 << 13u));
}

metal::float2 f16x2_(
    uint u
) {
    float _e3 = f16_value(u & 65535u);
    float _e6 = f16_value(u >> 16u);
    return metal::float2(_e3, _e6);
}

metal::float4 k4_(
    uint i_1,
    device type_5 const& K,
    constant _mslBufferSizes& _buffer_sizes
) {
    metal::uint2 u_1 = K[metal::min(unsigned(i_1), (_buffer_sizes.size1 - 0 - 8) / 8)];
    metal::float2 _e5 = f16x2_(u_1.x);
    metal::float2 _e7 = f16x2_(u_1.y);
    return metal::float4(_e5, _e7);
}

float v1_(
    uint i_2,
    device type_6 const& V,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e5 = V[metal::min(unsigned(i_2 >> 1u), (_buffer_sizes.size2 - 0 - 4) / 4)];
    float _e13 = f16_value((_e5 >> ((i_2 & 1u) * 16u)) & 65535u);
    return _e13;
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
, device type_3 const& q [[buffer(0)]]
, device type_5 const& K [[buffer(1)]]
, device type_6 const& V [[buffer(2)]]
, device type_7& part [[buffer(3)]]
, device type_9& ml [[buffer(4)]]
, constant P& p [[buffer(5)]]
, threadgroup type_10& qs
, threadgroup type_11& pr
, threadgroup type_12& sc
, threadgroup type_12& mx
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        qs = {};
        pr = {};
        sc = {};
        mx = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 m = metal::float4(-300000000000000000000000000000000000000.0);
    metal::float4 l = metal::float4(0.0);
    metal::float4 acc = metal::float4(0.0);
    uint k0_ = {};
    metal::float4 s4_ = {};
    uint i = {};
    uint h = {};
    float score = {};
    uint r = {};
    uint e = {};
    uint _e5 = p.splits;
    uint s_1 = naga_mod(wg.x, _e5);
    uint _e10 = p.splits;
    uint tg = naga_div(wg.x, _e10);
    uint g = naga_mod(tg, 4u);
    uint t = naga_div(tg, 4u);
    uint id = li.x;
    metal::float4 _e27 = q[metal::min(unsigned(((t * 1024u) + (g * 256u)) + id), (_buffer_sizes.size0 - 0 - 16) / 16)];
    qs.inner[id] = _e27;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint begin = s_1 * 512u;
    uint _e34 = p.position;
    uint end = metal::min(begin + 512u, (_e34 + t) + 1u);
    uint kk = naga_div(id, 4u);
    uint pp = naga_mod(id, 4u);
    uint hh = naga_div(id, 64u);
    uint k = naga_mod(id, 64u);
    uint _e49 = p.capacity;
    uint base = g * _e49;
    k0_ = begin;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e269 = k0_;
            k0_ = _e269 + 64u;
        }
        loop_init = false;
        uint _e61 = k0_;
        if (_e61 < end) {
        } else {
            break;
        }
        {
            s4_ = metal::float4(0.0);
            uint _e66 = k0_;
            if ((_e66 + kk) < end) {
                uint _e69 = k0_;
                uint kb = ((base + _e69) + kk) * 64u;
                i = 0u;
                uint2 loop_bound_1 = uint2(4294967295u);
                bool loop_init_1 = true;
                while(true) {
                    if (metal::all(loop_bound_1 == uint2(0u))) { break; }
                    loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
                    if (!loop_init_1) {
                        uint _e111 = i;
                        i = _e111 + 1u;
                    }
                    loop_init_1 = false;
                    uint _e76 = i;
                    if (_e76 < 16u) {
                    } else {
                        break;
                    }
                    {
                        uint _e80 = i;
                        uint c = pp + (4u * _e80);
                        metal::float4 _e84 = k4_(kb + c, K, _buffer_sizes);
                        metal::float4 _e85 = s4_;
                        metal::float4 _e88 = qs.inner[c];
                        metal::float4 _e94 = qs.inner[64u + c];
                        metal::float4 _e100 = qs.inner[128u + c];
                        metal::float4 _e106 = qs.inner[192u + c];
                        s4_ = _e85 + metal::float4(metal::dot(_e88, _e84), metal::dot(_e94, _e84), metal::dot(_e100, _e84), metal::dot(_e106, _e84));
                    }
                }
            }
            h = 0u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e131 = h;
                    h = _e131 + 1u;
                }
                loop_init_2 = false;
                uint _e115 = h;
                if (_e115 < 4u) {
                } else {
                    break;
                }
                {
                    uint _e119 = h;
                    uint _e127 = h;
                    float _e129 = s4_[_e127];
                    pr.inner[(((_e119 * 64u) + kk) * 4u) + pp] = _e129;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            score = -300000000000000000000000000000000000000.0;
            uint _e135 = k0_;
            if ((_e135 + k) < end) {
                float _e142 = pr.inner[id * 4u];
                float _e149 = pr.inner[(id * 4u) + 1u];
                float _e157 = pr.inner[(id * 4u) + 2u];
                float _e165 = pr.inner[(id * 4u) + 3u];
                score = (((_e142 + _e149) + _e157) + _e165) * 0.0625;
            }
            float _e171 = score;
            sc.inner[id] = _e171;
            float _e174 = score;
            mx.inner[id] = _e174;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            r = 32u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e193 = r;
                    r = _e193 >> 1u;
                }
                loop_init_3 = false;
                uint _e177 = r;
                if (_e177 > 0u) {
                } else {
                    break;
                }
                {
                    uint _e180 = r;
                    if (k < _e180) {
                        float _e186 = mx.inner[id];
                        uint _e188 = r;
                        float _e191 = mx.inner[id + _e188];
                        mx.inner[id] = metal::max(_e186, _e191);
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            metal::float4 _e196 = m;
            float _e199 = mx.inner[0];
            float _e202 = mx.inner[64];
            float _e205 = mx.inner[128];
            float _e208 = mx.inner[192];
            metal::float4 mn = metal::max(_e196, metal::float4(_e199, _e202, _e205, _e208));
            metal::float4 _e211 = m;
            metal::float4 corr = metal::exp(_e211 - mn);
            metal::float4 _e214 = acc;
            acc = _e214 * corr;
            metal::float4 _e216 = l;
            l = _e216 * corr;
            uint _e219 = k0_;
            uint n = metal::min(64u, end - _e219);
            uint _e222 = k0_;
            uint vb = ((base + _e222) * 256u) + id;
            e = 0u;
            uint2 loop_bound_4 = uint2(4294967295u);
            bool loop_init_4 = true;
            while(true) {
                if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                if (!loop_init_4) {
                    uint _e267 = e;
                    e = _e267 + 1u;
                }
                loop_init_4 = false;
                uint _e229 = e;
                if (_e229 < n) {
                } else {
                    break;
                }
                {
                    uint _e232 = e;
                    float _e234 = sc.inner[_e232];
                    uint _e237 = e;
                    float _e240 = sc.inner[64u + _e237];
                    uint _e243 = e;
                    float _e246 = sc.inner[128u + _e243];
                    uint _e249 = e;
                    float _e252 = sc.inner[192u + _e249];
                    metal::float4 pe = metal::exp(metal::float4(_e234, _e240, _e246, _e252) - mn);
                    metal::float4 _e256 = l;
                    l = _e256 + pe;
                    metal::float4 _e258 = acc;
                    uint _e259 = e;
                    float _e263 = v1_(vb + (_e259 * 256u), V, _buffer_sizes);
                    acc = _e258 + (pe * _e263);
                }
            }
            m = mn;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    uint _e274 = p.splits;
    uint o = (((((t * _e274) + s_1) * 16u) + (g * 4u)) * 256u) + id;
    float _e288 = acc.x;
    part[metal::min(unsigned(o), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e288;
    float _e294 = acc.y;
    part[metal::min(unsigned(o + 256u), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e294;
    float _e300 = acc.z;
    part[metal::min(unsigned(o + 512u), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e300;
    float _e306 = acc.w;
    part[metal::min(unsigned(o + 768u), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e306;
    if (id < 4u) {
        uint _e312 = p.splits;
        float _e323 = m[id];
        float _e325 = l[id];
        ml[metal::min(unsigned(((((t * _e312) + s_1) * 16u) + (g * 4u)) + id), (_buffer_sizes.size4 - 0 - 8) / 8)] = metal::float2(_e323, _e325);
        return;
    } else {
        return;
    }
}
