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

typedef uint type_1[1];
typedef float type_3[1];
struct type_6 {
    metal::float4 inner[128];
};
uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 group [[threadgroup_position_in_grid]]
, uint tid [[thread_index_in_threadgroup]]
, metal::uint3 __local_invocation_id [[thread_position_in_threadgroup]]
, device type_1 const& gate [[buffer(0)]]
, device type_1 const& up [[buffer(1)]]
, device type_3 const& x [[buffer(2)]]
, device type_3& gateOut [[buffer(3)]]
, device type_3& hidden [[buffer(4)]]
, constant metal::uint4& shape [[buffer(5)]]
, threadgroup type_6& gates
, threadgroup type_6& ups
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(__local_invocation_id == metal::uint3(0u))) {
        gates = {};
        ups = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float4 g = metal::float4(0.0);
    metal::float4 u = metal::float4(0.0);
    uint pair = 0u;
    uint step = 32u;
    bool local = {};
    uint lane = tid & 63u;
    uint row = (2u * group.x) + naga_div(tid, 64u);
    uint token = 4u * group.y;
    uint blockByte = naga_div(lane, 32u) * 18u;
    uint dataByte = (blockByte + 2u) + (lane & 15u);
    uint shift = ((dataByte & 3u) * 8u) + (naga_div(lane & 31u, 16u) * 4u);
    uint _e42 = shape.x;
    metal::uint4 offsets = metal::min(metal::uint4(token) + metal::uint4(0u, 1u, 2u, 3u), metal::uint4(_e42 - 1u)) * 4096u;
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e140 = pair;
            pair = _e140 + 1u;
        }
        loop_init = false;
        uint _e57 = pair;
        if (_e57 < 64u) {
        } else {
            break;
        }
        {
            uint _e62 = pair;
            uint base = (row * 576u) + (_e62 * 9u);
            uint scaleWord = base + naga_div(blockByte, 4u);
            uint scaleShift = (blockByte & 3u) * 8u;
            uint _e75 = gate[metal::min(unsigned(scaleWord), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint _e81 = up[metal::min(unsigned(scaleWord), (_buffer_sizes.size1 - 0 - 4) / 4)];
            metal::float2 scale = metal::float2(float2(as_type<half2>((_e75 >> scaleShift))).x, float2(as_type<half2>((_e81 >> scaleShift))).x);
            uint word = base + naga_div(dataByte, 4u);
            uint _e91 = gate[metal::min(unsigned(word), (_buffer_sizes.size0 - 0 - 4) / 4)];
            uint _e94 = up[metal::min(unsigned(word), (_buffer_sizes.size1 - 0 - 4) / 4)];
            metal::uint2 nibble = (metal::uint2(_e91, _e94) >> metal::uint2(shift)) & metal::uint2(15u);
            metal::float2 weight = scale * (static_cast<metal::float2>(nibble) - metal::float2(8.0));
            uint _e106 = pair;
            uint col = (_e106 * 64u) + lane;
            float _e114 = x[metal::min(unsigned(offsets.x + col), (_buffer_sizes.size2 - 0 - 4) / 4)];
            float _e119 = x[metal::min(unsigned(offsets.y + col), (_buffer_sizes.size2 - 0 - 4) / 4)];
            float _e124 = x[metal::min(unsigned(offsets.z + col), (_buffer_sizes.size2 - 0 - 4) / 4)];
            float _e129 = x[metal::min(unsigned(offsets.w + col), (_buffer_sizes.size2 - 0 - 4) / 4)];
            metal::float4 activation = metal::float4(_e114, _e119, _e124, _e129);
            metal::float4 _e131 = g;
            g = _e131 + (weight.x * activation);
            metal::float4 _e135 = u;
            u = _e135 + (weight.y * activation);
        }
    }
    metal::float4 _e144 = g;
    gates.inner[tid] = _e144;
    metal::float4 _e147 = u;
    ups.inner[tid] = _e147;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e173 = step;
            step = _e173 >> 1u;
        }
        loop_init_1 = false;
        uint _e150 = step;
        if (_e150 > 0u) {
        } else {
            break;
        }
        {
            uint _e153 = step;
            if (lane < _e153) {
                metal::float4 _e157 = gates.inner[tid];
                uint _e159 = step;
                metal::float4 _e162 = gates.inner[tid + _e159];
                gates.inner[tid] = _e157 + _e162;
                metal::float4 _e166 = ups.inner[tid];
                uint _e168 = step;
                metal::float4 _e171 = ups.inner[tid + _e168];
                ups.inner[tid] = _e166 + _e171;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (lane < 4u) {
        uint _e183 = shape.x;
        local = (token + lane) < _e183;
    } else {
        local = false;
    }
    bool _e186 = local;
    if (_e186) {
        float gateValue = gates.inner[tid - lane][lane];
        float upValue = ups.inner[tid - lane][lane];
        uint index = ((token + lane) * 12288u) + row;
        gateOut[metal::min(unsigned(index), (_buffer_sizes.size3 - 0 - 4) / 4)] = gateValue;
        hidden[metal::min(unsigned(index), (_buffer_sizes.size4 - 0 - 4) / 4)] = (gateValue / (1.0 + metal::exp(-(gateValue)))) * upValue;
        return;
    } else {
        return;
    }
}
