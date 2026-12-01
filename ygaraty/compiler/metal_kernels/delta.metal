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
    uint p0_;
    uint p1_;
    uint p2_;
};
typedef float type_2[1];
struct type_3 {
    float inner[128];
};
struct type_4 {
    float inner[256];
};

float softplus(
    float x
) {
    if (x > 20.0) {
        return x;
    }
    return metal::log(1.0 + metal::exp(x));
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 wg [[threadgroup_position_in_grid]]
, metal::uint3 li [[thread_position_in_threadgroup]]
, device type_2 const& qkv [[buffer(0)]]
, device type_2 const& ab [[buffer(1)]]
, device type_2 const& head [[buffer(2)]]
, device type_2& S [[buffer(3)]]
, device type_2& out [[buffer(4)]]
, constant P& p [[buffer(5)]]
, threadgroup type_3& qs
, threadgroup type_3& ks
, threadgroup type_4& red
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        qs = {};
        ks = {};
        red = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    type_3 s = {};
    uint k = 0u;
    uint t = 0u;
    uint m = {};
    float kv = {};
    uint k_1 = {};
    float o = {};
    uint k_2 = {};
    uint k_3 = 0u;
    uint h = wg.x;
    uint j = li.x;
    uint kh = naga_mod(h, 16u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e25 = k;
            k = _e25 + 1u;
        }
        loop_init = false;
        uint _e9 = k;
        if (_e9 < 128u) {
        } else {
            break;
        }
        {
            uint _e12 = k;
            uint _e17 = k;
            float _e23 = S[metal::min(unsigned((((h * 128u) + _e17) * 128u) + j), (_buffer_sizes.size3 - 0 - 4) / 4)];
            s.inner[_e12] = _e23;
        }
    }
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e227 = t;
            t = _e227 + 1u;
        }
        loop_init_1 = false;
        uint _e29 = t;
        uint _e32 = p.tokens;
        if (_e29 < _e32) {
        } else {
            break;
        }
        {
            uint _e34 = t;
            uint row = _e34 * 8192u;
            float q = qkv[metal::min(unsigned((row + (kh * 128u)) + j), (_buffer_sizes.size0 - 0 - 4) / 4)];
            float kk = qkv[metal::min(unsigned(((row + 2048u) + (kh * 128u)) + j), (_buffer_sizes.size0 - 0 - 4) / 4)];
            float v = qkv[metal::min(unsigned(((row + 4096u) + (h * 128u)) + j), (_buffer_sizes.size0 - 0 - 4) / 4)];
            red.inner[j] = q * q;
            red.inner[128u + j] = kk * kk;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            m = 64u;
            uint2 loop_bound_2 = uint2(4294967295u);
            bool loop_init_2 = true;
            while(true) {
                if (metal::all(loop_bound_2 == uint2(0u))) { break; }
                loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
                if (!loop_init_2) {
                    uint _e99 = m;
                    m = _e99 >> 1u;
                }
                loop_init_2 = false;
                uint _e72 = m;
                if (_e72 > 0u) {
                } else {
                    break;
                }
                {
                    uint _e75 = m;
                    if (j < _e75) {
                        float _e79 = red.inner[j];
                        uint _e81 = m;
                        float _e84 = red.inner[j + _e81];
                        red.inner[j] = _e79 + _e84;
                        float _e90 = red.inner[128u + j];
                        uint _e94 = m;
                        float _e97 = red.inner[(128u + j) + _e94];
                        red.inner[128u + j] = _e90 + _e97;
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
            float _e106 = red.inner[0];
            qs.inner[j] = (q * metal::rsqrt(_e106 + 0.000001)) / 11.313708;
            float _e117 = red.inner[128];
            ks.inner[j] = kk * metal::rsqrt(_e117 + 0.000001);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            uint _e123 = t;
            float a = ab[metal::min(unsigned((_e123 * 64u) + h), (_buffer_sizes.size1 - 0 - 4) / 4)];
            uint _e130 = t;
            float b = ab[metal::min(unsigned(((_e130 * 64u) + 32u) + h), (_buffer_sizes.size1 - 0 - 4) / 4)];
            float beta = 1.0 / (1.0 + metal::exp(-(b)));
            float _e146 = head[metal::min(unsigned(h), (_buffer_sizes.size2 - 0 - 4) / 4)];
            float _e151 = head[metal::min(unsigned(32u + h), (_buffer_sizes.size2 - 0 - 4) / 4)];
            float _e153 = softplus(a + _e151);
            float decay = metal::exp(_e146 * _e153);
            kv = 0.0;
            k_1 = 0u;
            uint2 loop_bound_3 = uint2(4294967295u);
            bool loop_init_3 = true;
            while(true) {
                if (metal::all(loop_bound_3 == uint2(0u))) { break; }
                loop_bound_3 -= uint2(loop_bound_3.y == 0u, 1u);
                if (!loop_init_3) {
                    uint _e180 = k_1;
                    k_1 = _e180 + 1u;
                }
                loop_init_3 = false;
                uint _e160 = k_1;
                if (_e160 < 128u) {
                } else {
                    break;
                }
                {
                    uint _e163 = k_1;
                    uint _e165 = k_1;
                    float _e167 = s.inner[_e165];
                    s.inner[_e163] = _e167 * decay;
                    float _e169 = kv;
                    uint _e170 = k_1;
                    float _e172 = s.inner[_e170];
                    uint _e174 = k_1;
                    float _e176 = ks.inner[_e174];
                    kv = _e169 + (_e172 * _e176);
                }
            }
            float _e182 = kv;
            float delta = (v - _e182) * beta;
            o = 0.0;
            k_2 = 0u;
            uint2 loop_bound_4 = uint2(4294967295u);
            bool loop_init_4 = true;
            while(true) {
                if (metal::all(loop_bound_4 == uint2(0u))) { break; }
                loop_bound_4 -= uint2(loop_bound_4.y == 0u, 1u);
                if (!loop_init_4) {
                    uint _e214 = k_2;
                    k_2 = _e214 + 1u;
                }
                loop_init_4 = false;
                uint _e189 = k_2;
                if (_e189 < 128u) {
                } else {
                    break;
                }
                {
                    uint _e192 = k_2;
                    uint _e194 = k_2;
                    float _e196 = s.inner[_e194];
                    uint _e198 = k_2;
                    float _e200 = ks.inner[_e198];
                    s.inner[_e192] = _e196 + (_e200 * delta);
                    float _e203 = o;
                    uint _e204 = k_2;
                    float _e206 = s.inner[_e204];
                    uint _e208 = k_2;
                    float _e210 = qs.inner[_e208];
                    o = _e203 + (_e206 * _e210);
                }
            }
            uint _e217 = t;
            float _e225 = o;
            out[metal::min(unsigned(((_e217 * 4096u) + (h * 128u)) + j), (_buffer_sizes.size4 - 0 - 4) / 4)] = _e225;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    uint2 loop_bound_5 = uint2(4294967295u);
    bool loop_init_5 = true;
    while(true) {
        if (metal::all(loop_bound_5 == uint2(0u))) { break; }
        loop_bound_5 -= uint2(loop_bound_5.y == 0u, 1u);
        if (!loop_init_5) {
            uint _e247 = k_3;
            k_3 = _e247 + 1u;
        }
        loop_init_5 = false;
        uint _e231 = k_3;
        if (_e231 < 128u) {
        } else {
            break;
        }
        {
            uint _e237 = k_3;
            uint _e243 = k_3;
            float _e245 = s.inner[_e243];
            S[metal::min(unsigned((((h * 128u) + _e237) * 128u) + j), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e245;
        }
    }
    return;
}
