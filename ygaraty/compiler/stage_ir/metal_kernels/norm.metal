// language: metal2.4
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size0;
    uint size1;
    uint size2;
    uint size3;
};

struct P {
    uint size;
    uint groups;
    uint in_stride;
    uint in_group;
    uint out_stride;
    uint out_group;
    uint gate_stride;
    uint gate_group;
    uint in_offset;
    uint out_offset;
    uint gate_offset;
    uint use_gate;
    float eps;
    uint p0_;
    uint p1_;
    uint p2_;
};
typedef float type_2[1];
struct type_3 {
    float inner[256];
};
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
, device type_2 const& x [[buffer(0)]]
, device type_2 const& wt [[buffer(1)]]
, device type_2 const& gate [[buffer(2)]]
, device type_2& y [[buffer(3)]]
, constant P& p [[buffer(4)]]
, threadgroup type_3& part
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(li == metal::uint3(0u))) {
        part = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float s = 0.0;
    uint e = {};
    uint k = 128u;
    uint e_1 = {};
    float v = {};
    uint _e5 = p.groups;
    uint t = naga_div(wg.x, _e5);
    uint _e10 = p.groups;
    uint g = naga_mod(wg.x, _e10);
    uint _e14 = p.in_stride;
    uint _e18 = p.in_group;
    uint _e23 = p.in_offset;
    uint xi = ((t * _e14) + (g * _e18)) + _e23;
    e = li.x;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e42 = e;
            e = _e42 + 256u;
        }
        loop_init = false;
        uint _e29 = e;
        uint _e32 = p.size;
        if (_e29 < _e32) {
        } else {
            break;
        }
        {
            uint _e35 = e;
            float v_1 = x[metal::min(unsigned(xi + _e35), (_buffer_sizes.size0 - 0 - 4) / 4)];
            float _e39 = s;
            s = _e39 + (v_1 * v_1);
        }
    }
    float _e48 = s;
    part.inner[li.x] = _e48;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e68 = k;
            k = _e68 >> 1u;
        }
        loop_init_1 = false;
        uint _e51 = k;
        if (_e51 > 0u) {
        } else {
            break;
        }
        {
            uint _e55 = k;
            if (li.x < _e55) {
                float _e60 = part.inner[li.x];
                uint _e63 = k;
                float _e66 = part.inner[li.x + _e63];
                part.inner[li.x] = _e60 + _e66;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    float _e73 = part.inner[0];
    uint _e76 = p.size;
    float _e81 = p.eps;
    float r = metal::rsqrt((_e73 / static_cast<float>(_e76)) + _e81);
    uint _e86 = p.out_stride;
    uint _e90 = p.out_group;
    uint _e95 = p.out_offset;
    uint yi = ((t * _e86) + (g * _e90)) + _e95;
    uint _e99 = p.gate_stride;
    uint _e103 = p.gate_group;
    uint _e108 = p.gate_offset;
    uint gi = ((t * _e99) + (g * _e103)) + _e108;
    e_1 = li.x;
    uint2 loop_bound_2 = uint2(4294967295u);
    bool loop_init_2 = true;
    while(true) {
        if (metal::all(loop_bound_2 == uint2(0u))) { break; }
        loop_bound_2 -= uint2(loop_bound_2.y == 0u, 1u);
        if (!loop_init_2) {
            uint _e151 = e_1;
            e_1 = _e151 + 256u;
        }
        loop_init_2 = false;
        uint _e112 = e_1;
        uint _e115 = p.size;
        if (_e112 < _e115) {
        } else {
            break;
        }
        {
            uint _e118 = e_1;
            float _e121 = x[metal::min(unsigned(xi + _e118), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint _e124 = e_1;
            float _e126 = wt[metal::min(unsigned(_e124), (_buffer_sizes.size1 - 0 - 4) / 4)];
            v = (_e121 * r) * _e126;
            uint _e131 = p.use_gate;
            if (_e131 == 1u) {
                uint _e135 = e_1;
                float z = gate[metal::min(unsigned(gi + _e135), (_buffer_sizes.size2 - 0 - 4) / 4)];
                float _e139 = v;
                v = _e139 * (z / (1.0 + metal::exp(-(z))));
            }
            uint _e147 = e_1;
            float _e150 = v;
            y[metal::min(unsigned(yi + _e147), (_buffer_sizes.size3 - 0 - 4) / 4)] = _e150;
        }
    }
    return;
}
