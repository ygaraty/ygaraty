// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
};

struct P {
    uint n;
    uint p0_;
    uint p1_;
    uint p2_;
};
typedef float type_2[1];
typedef uint type_3[1];
struct type_4 {
    float inner[256];
};
struct type_5 {
    uint inner[256];
};

struct main_Input {
};
kernel void main_(
  metal::uint3 li [[thread_position_in_threadgroup]]
, device type_2 const& x [[buffer(0)]]
, device type_3& out [[buffer(1)]]
, constant P& p [[buffer(2)]]
, threadgroup type_4& bv
, threadgroup type_5& bi
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        bv = {};
        bi = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float v = -300000000000000000000000000000000000000.0;
    uint i = 4294967295u;
    uint e = {};
    uint s = 128u;
    bool local = {};
    bool local_1 = {};
    e = li.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e23 = e;
            e = _e23 + 256u;
        }
        loop_init = false;
        uint _e7 = e;
        uint _e10 = p.n;
        if (_e7 < _e10) {
        } else {
            break;
        }
        {
            uint _e13 = e;
            float _e15 = x[metal::min(unsigned(_e13), (_buffer_sizes.size0 - 0 - 4) / 4)];
            float _e16 = v;
            if (_e15 > _e16) {
                uint _e19 = e;
                float _e21 = x[metal::min(unsigned(_e19), (_buffer_sizes.size0 - 0 - 4) / 4)];
                v = _e21;
                uint _e22 = e;
                i = _e22;
            }
        }
    }
    float _e29 = v;
    bv.inner[li.x] = _e29;
    uint _e33 = i;
    bi.inner[li.x] = _e33;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e84 = s;
            s = _e84 >> 1u;
        }
        loop_init_1 = false;
        uint _e36 = s;
        if (_e36 > 0u) {
        } else {
            break;
        }
        {
            uint _e40 = s;
            if (li.x < _e40) {
                uint _e44 = s;
                float ov = bv.inner[li.x + _e44];
                uint _e50 = s;
                uint oi = bi.inner[li.x + _e50];
                float _e57 = bv.inner[li.x];
                if (!((ov > _e57))) {
                    float _e65 = bv.inner[li.x];
                    if (ov == _e65) {
                        uint _e72 = bi.inner[li.x];
                        local_1 = oi < _e72;
                    } else {
                        local_1 = false;
                    }
                    bool _e75 = local_1;
                    local = _e75;
                } else {
                    local = true;
                }
                bool _e77 = local;
                if (_e77) {
                    bv.inner[li.x] = ov;
                    bi.inner[li.x] = oi;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (li.x == 0u) {
        uint _e94 = bi.inner[0];
        out[metal::min(unsigned(0), (_buffer_sizes.size1 - 0 - 4) / 4)] = _e94;
        return;
    } else {
        return;
    }
}
