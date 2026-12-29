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
    uint size5;
    uint size6;
    uint size7;
};

typedef uint type_1[1];
typedef float type_4[1];
struct type_6 {
    metal::float3 inner[128];
};

uint naga_div(uint lhs, uint rhs) {
    return lhs / metal::select(rhs, 1u, rhs == 0u);
}

metal::float2 unpack_qkv(
    uint base,
    uint j,
    device type_1 const& qkv,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e6 = qkv[metal::min(unsigned(naga_div(base, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
    float scale = float2(as_type<half2>((_e6 >> ((base & 2u) * 8u)))).x;
    uint byte = (base + 2u) + j;
    uint _e21 = qkv[metal::min(unsigned(naga_div(byte, 4u)), (_buffer_sizes.size0 - 0 - 4) / 4)];
    uint q = _e21 >> ((byte & 3u) * 8u);
    return (metal::float2(static_cast<float>(q & 15u), static_cast<float>((q >> 4u) & 15u)) - metal::float2(8.0)) * scale;
}

metal::float2 unpack_gate(
    uint base_1,
    uint j_1,
    device type_1 const& gate,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e6 = gate[metal::min(unsigned(naga_div(base_1, 4u)), (_buffer_sizes.size1 - 0 - 4) / 4)];
    float scale_1 = float2(as_type<half2>((_e6 >> ((base_1 & 2u) * 8u)))).x;
    uint byte_1 = (base_1 + 2u) + j_1;
    uint _e21 = gate[metal::min(unsigned(naga_div(byte_1, 4u)), (_buffer_sizes.size1 - 0 - 4) / 4)];
    uint q_1 = _e21 >> ((byte_1 & 3u) * 8u);
    return (metal::float2(static_cast<float>(q_1 & 15u), static_cast<float>((q_1 >> 4u) & 15u)) - metal::float2(8.0)) * scale_1;
}

metal::float2 unpack_alpha(
    uint base_2,
    uint j_2,
    device type_1 const& alpha,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e6 = alpha[metal::min(unsigned(naga_div(base_2, 4u)), (_buffer_sizes.size2 - 0 - 4) / 4)];
    float scale_2 = float2(as_type<half2>((_e6 >> ((base_2 & 2u) * 8u)))).x;
    uint byte_2 = (base_2 + 2u) + j_2;
    uint _e21 = alpha[metal::min(unsigned(naga_div(byte_2, 4u)), (_buffer_sizes.size2 - 0 - 4) / 4)];
    uint q_2 = _e21 >> ((byte_2 & 3u) * 8u);
    return (metal::float2(static_cast<float>(q_2 & 15u), static_cast<float>((q_2 >> 4u) & 15u)) - metal::float2(8.0)) * scale_2;
}

metal::float2 unpack_beta(
    uint base_3,
    uint j_3,
    device type_1 const& beta,
    constant _mslBufferSizes& _buffer_sizes
) {
    uint _e6 = beta[metal::min(unsigned(naga_div(base_3, 4u)), (_buffer_sizes.size3 - 0 - 4) / 4)];
    float scale_3 = float2(as_type<half2>((_e6 >> ((base_3 & 2u) * 8u)))).x;
    uint byte_3 = (base_3 + 2u) + j_3;
    uint _e21 = beta[metal::min(unsigned(naga_div(byte_3, 4u)), (_buffer_sizes.size3 - 0 - 4) / 4)];
    uint q_3 = _e21 >> ((byte_3 & 3u) * 8u);
    return (metal::float2(static_cast<float>(q_3 & 15u), static_cast<float>((q_3 >> 4u) & 15u)) - metal::float2(8.0)) * scale_3;
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 group [[threadgroup_position_in_grid]]
, uint tid [[thread_index_in_threadgroup]]
, metal::uint3 __local_invocation_id [[thread_position_in_threadgroup]]
, device type_1 const& qkv [[buffer(0)]]
, device type_1 const& gate [[buffer(1)]]
, device type_1 const& alpha [[buffer(2)]]
, device type_1 const& beta [[buffer(3)]]
, device type_4 const& x [[buffer(4)]]
, device type_4& big [[buffer(5)]]
, device type_4& z [[buffer(6)]]
, device type_4& ab [[buffer(7)]]
, threadgroup type_6& partial
, constant _mslBufferSizes& _buffer_sizes [[buffer(30)]]
) {
    if (metal::all(__local_invocation_id == metal::uint3(0u))) {
        partial = {};
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    metal::float3 acc = metal::float3(0.0);
    uint b = {};
    uint step = 64u;
    bool small = group.x >= 4096u;
    uint row = naga_mod(group.x, 4096u);
    uint j_4 = naga_mod(tid, 16u);
    b = naga_div(tid, 16u);
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            uint _e69 = b;
            b = _e69 + 8u;
        }
        loop_init = false;
        uint _e16 = b;
        if (_e16 < 128u) {
        } else {
            break;
        }
        {
            uint _e21 = b;
            uint base_4 = ((row * 128u) + _e21) * 18u;
            uint _e26 = b;
            float _e31 = x[metal::min(unsigned((_e26 * 32u) + j_4), (_buffer_sizes.size4 - 0 - 4) / 4)];
            uint _e33 = b;
            float _e40 = x[metal::min(unsigned(((_e33 * 32u) + j_4) + 16u), (_buffer_sizes.size4 - 0 - 4) / 4)];
            metal::float2 input = metal::float2(_e31, _e40);
            if (small) {
                float _e43 = acc.x;
                metal::float2 _e44 = unpack_alpha(base_4, j_4, alpha, _buffer_sizes);
                acc.x = _e43 + metal::dot(_e44, input);
                float _e48 = acc.y;
                metal::float2 _e49 = unpack_beta(base_4, j_4, beta, _buffer_sizes);
                acc.y = _e48 + metal::dot(_e49, input);
            } else {
                float _e53 = acc.x;
                metal::float2 _e54 = unpack_qkv(base_4, j_4, qkv, _buffer_sizes);
                acc.x = _e53 + metal::dot(_e54, input);
                float _e58 = acc.y;
                metal::float2 _e61 = unpack_qkv(base_4 + 9437184u, j_4, qkv, _buffer_sizes);
                acc.y = _e58 + metal::dot(_e61, input);
                float _e65 = acc.z;
                metal::float2 _e66 = unpack_gate(base_4, j_4, gate, _buffer_sizes);
                acc.z = _e65 + metal::dot(_e66, input);
            }
        }
    }
    metal::float3 _e74 = acc;
    partial.inner[tid] = _e74;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint2 loop_bound_1 = uint2(4294967295u);
    bool loop_init_1 = true;
    while(true) {
        if (metal::all(loop_bound_1 == uint2(0u))) { break; }
        loop_bound_1 -= uint2(loop_bound_1.y == 0u, 1u);
        if (!loop_init_1) {
            uint _e91 = step;
            step = _e91 >> 1u;
        }
        loop_init_1 = false;
        uint _e77 = step;
        if (_e77 > 0u) {
        } else {
            break;
        }
        {
            uint _e80 = step;
            if (tid < _e80) {
                metal::float3 _e84 = partial.inner[tid];
                uint _e86 = step;
                metal::float3 _e89 = partial.inner[tid + _e86];
                partial.inner[tid] = _e84 + _e89;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u) {
        metal::float3 v = partial.inner[0];
        if (small) {
            ab[metal::min(unsigned(row), (_buffer_sizes.size7 - 0 - 4) / 4)] = v.x;
            ab[metal::min(unsigned(32u + row), (_buffer_sizes.size7 - 0 - 4) / 4)] = v.y;
            return;
        } else {
            big[metal::min(unsigned(row), (_buffer_sizes.size5 - 0 - 4) / 4)] = v.x;
            big[metal::min(unsigned(row + 4096u), (_buffer_sizes.size5 - 0 - 4) / 4)] = v.y;
            z[metal::min(unsigned(row), (_buffer_sizes.size6 - 0 - 4) / 4)] = v.z;
            return;
        }
    } else {
        return;
    }
}
