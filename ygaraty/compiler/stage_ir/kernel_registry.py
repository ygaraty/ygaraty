"""Unified Metal, Vulkan, and WebGPU kernel registry and Stage Image IR v2 linker.

Maps symbolic Stage Image IR kernel IDs (shared across Qwen4, Qwen3.5, S5,
Muse Glimmer, Pascal, Inkling2, and future MoE/dense models) to their concrete
Metal (.metal), Vulkan (.comp / SPIR-V), and WebGPU (.wgsl) entry points,
workgroup geometries, descriptor layouts, specialization constants, and
content-addressed cache keys.
"""

from __future__ import annotations

import copy
import hashlib
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .stage_ir import validate_stage_image

NATIVE_DIR = Path(__file__).resolve().parents[2] / "backends" / "native"
METAL_QWEN4_SOURCE = NATIVE_DIR / "qwen4_metal_stage.metal"
VULKAN_QWEN4_SOURCE = NATIVE_DIR / "qwen4_vulkan_stage.comp"
METAL_PACKED_DIR = Path(__file__).with_name("metal_kernels")
VULKAN_QWEN35_SOURCE = Path(__file__).with_name("vulkan_kernels") / "qwen35_vulkan.comp"
WGSL_PACKED_DIR = Path(__file__).resolve().parents[1] / "legacy_packed" / "qwen9b_wgsl"

# Canonical mapping from symbolic StageIR kernel IDs to bundled WGSL shaders.
WGSL_KERNEL_FILES: dict[str, str] = {
    "embed_hc_init": "gather_Q6_K.wgsl",
    "hc_mix": "combine.wgsl",
    "ple_inject": "conv.wgsl",
    "rms_norm": "norm.wgsl",
    "silu_mul": "silu_mul.wgsl",
    "deltanet_step": "delta.wgsl",
    "delta_conv": "conv.wgsl",
    "grouped_attention_decode": "attention_f16.wgsl",
    "qsa_sparse_attn": "attention_f16.wgsl",
    "moe_combine_hc": "combine.wgsl",
    "lm_head_gemv": "matvec4_Q6_K.wgsl",
    "argmax_vocab": "argmax.wgsl",
    "fused_qkv_gate_ab": "matvec4_Q4_K.wgsl",
    "fused_norm_qkv_gate_ab": "matvec4_Q4_K.wgsl",
    "fused_attn_qkv": "matvec4_Q4_K.wgsl",
    "fused_norm_attn_qkv": "matvec4_Q4_K.wgsl",
    "fused_gate_up_swiglu": "matvec4_Q4_K.wgsl",
    "fused_norm_gate_up_swiglu": "matvec4_Q4_K.wgsl",
    "down_residual_add": "matvec4_Q6_K.wgsl",
    "gemv_dense_q4k": "matvec4_Q4_K.wgsl",
    "gemv_Q4_K": "matvec4_Q4_K.wgsl",
    "gemv_Q6_K": "matvec4_Q6_K.wgsl",
    "gemv_Q4_0": "matmul_Q4_0.wgsl",
    "gemv_Q8_0": "matvecB16x4x8_Q8_0.wgsl",
}


@dataclass(frozen=True)
class KernelSpec:
    """Declarative backend mapping for one symbolic IR kernel."""

    kernel_id: str
    metal_entry: str
    vulkan_define: str
    metal_threads: tuple[int, int, int] = (128, 1, 1)
    vulkan_bindings: tuple[str, ...] = ("storage", "storage", "storage")
    metal_source: Path = METAL_QWEN4_SOURCE
    vulkan_source: Path = VULKAN_QWEN4_SOURCE
    push_bytes: int = 16


# Canonical registry shared by Qwen4 and future MoE/hybrid/dense models.
KERNEL_REGISTRY: dict[str, KernelSpec] = {
    "embed_hc_init": KernelSpec(
        kernel_id="embed_hc_init",
        metal_entry="embed_bf16_broadcast",
        vulkan_define="SHADER_embed_bf16_broadcast",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
    ),
    "hc_mix": KernelSpec(
        kernel_id="hc_mix",
        metal_entry="qwen4_element",
        vulkan_define="SHADER_qwen4_element",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage"),
    ),
    "ple_inject": KernelSpec(
        kernel_id="ple_inject",
        metal_entry="ple_conv",
        vulkan_define="SHADER_ple_conv",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
    ),
    "rms_norm": KernelSpec(
        kernel_id="rms_norm",
        metal_entry="rms_norm",
        vulkan_define="SHADER_rms_norm",
        metal_threads=(256, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=32,
    ),
    "silu_mul": KernelSpec(
        kernel_id="silu_mul",
        metal_entry="silu_mul",
        vulkan_define="SHADER_silu_mul",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage"),
        vulkan_source=VULKAN_QWEN35_SOURCE,
    ),
    "deltanet_step": KernelSpec(
        kernel_id="deltanet_step",
        metal_entry="delta_recurrence",
        vulkan_define="SHADER_delta_recurrence",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage"),
    ),
    "delta_conv": KernelSpec(
        kernel_id="delta_conv",
        metal_entry="delta_conv",
        vulkan_define="SHADER_delta_conv",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
    ),
    "qsa_select_pools": KernelSpec(
        kernel_id="qsa_select_pools",
        metal_entry="qsa_topk_512",
        vulkan_define="SHADER_qsa_topk_512",
        metal_threads=(256, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage"),
    ),
    "qsa_sparse_attn": KernelSpec(
        kernel_id="qsa_sparse_attn",
        metal_entry="qsa_sparse_attn_q8",
        vulkan_define="SHADER_qsa_sparse_attn_q8",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
    ),
    "moe_router_topk": KernelSpec(
        kernel_id="moe_router_topk",
        metal_entry="moe_topk",
        vulkan_define="SHADER_moe_topk",
        metal_threads=(256, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage"),
    ),
    "moe_fgu_quant": KernelSpec(
        kernel_id="moe_fgu_quant",
        metal_entry="moe_fgu_IQ2_S",
        vulkan_define="SHADER_moe_fgu",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage"),
    ),
    "moe_down_quant": KernelSpec(
        kernel_id="moe_down_quant",
        metal_entry="moe_down_IQ2_S",
        vulkan_define="SHADER_moe_down",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage"),
    ),
    "moe_combine_hc": KernelSpec(
        kernel_id="moe_combine_hc",
        metal_entry="qwen4_element",
        vulkan_define="SHADER_qwen4_element",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
    ),
    "lm_head_gemv": KernelSpec(
        kernel_id="lm_head_gemv",
        metal_entry="gemv_Q6_K",
        vulkan_define="SHADER_gemv_Q6_K",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
        vulkan_source=VULKAN_QWEN35_SOURCE,
    ),
    "argmax_vocab": KernelSpec(
        kernel_id="argmax_vocab",
        metal_entry="argmax_vocab",
        vulkan_define="SHADER_argmax_vocab",
        metal_threads=(256, 1, 1),
        vulkan_bindings=("storage", "storage"),
        vulkan_source=VULKAN_QWEN35_SOURCE,
    ),
    "mtp_draft_step": KernelSpec(
        kernel_id="mtp_draft_step",
        metal_entry="mtp_concat",
        vulkan_define="SHADER_mtp_concat",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage"),
    ),
    "dflash_draft_step": KernelSpec(
        kernel_id="dflash_draft_step",
        metal_entry="df_causal_attn",
        vulkan_define="SHADER_df_causal_attn",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage"),
    ),
    # Dense/hybrid Qwen3.5 & S5 parameterized fused decode kernels
    "fused_qkv_gate_ab": KernelSpec(
        kernel_id="fused_qkv_gate_ab",
        metal_entry="q4k_delta_fused",
        vulkan_define="SHADER_fused_qkv_gate_ab",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_delta_fused.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=32,
    ),
    "fused_norm_qkv_gate_ab": KernelSpec(
        kernel_id="fused_norm_qkv_gate_ab",
        metal_entry="q4k_norm_delta_fused",
        vulkan_define="SHADER_fused_norm_qkv_gate_ab",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_delta_fused.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=32,
    ),
    "fused_attn_qkv": KernelSpec(
        kernel_id="fused_attn_qkv",
        metal_entry="q4k_attn_qkv_fused",
        vulkan_define="SHADER_fused_attn_qkv",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_delta_fused.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=32,
    ),
    "fused_norm_attn_qkv": KernelSpec(
        kernel_id="fused_norm_attn_qkv",
        metal_entry="q4k_norm_attn_qkv_fused",
        vulkan_define="SHADER_fused_norm_attn_qkv",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_delta_fused.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=32,
    ),
    "fused_gate_up_swiglu": KernelSpec(
        kernel_id="fused_gate_up_swiglu",
        metal_entry="q4k_gate_up_swiglu",
        vulkan_define="SHADER_fused_gate_up_swiglu",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_gate_up_swiglu.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=16,
    ),
    "fused_norm_gate_up_swiglu": KernelSpec(
        kernel_id="fused_norm_gate_up_swiglu",
        metal_entry="q4k_norm_gate_up_swiglu",
        vulkan_define="SHADER_fused_norm_gate_up_swiglu",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_gate_up_swiglu.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=16,
    ),
    "down_residual_add": KernelSpec(
        kernel_id="down_residual_add",
        metal_entry="q6k_down_res",
        vulkan_define="SHADER_down_residual_add",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_q6k_down_res.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=16,
    ),
    "grouped_attention_decode": KernelSpec(
        kernel_id="grouped_attention_decode",
        metal_entry="dense_attn_q8",
        vulkan_define="SHADER_dense_attn_q8",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
    ),
    "gemv_dense_q4k": KernelSpec(
        kernel_id="gemv_dense_q4k",
        metal_entry="gemv_Q4_K",
        vulkan_define="SHADER_gemv_Q4_K",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
        vulkan_source=VULKAN_QWEN35_SOURCE,
    ),
}


for entry in ("embed_q4k", "embed_q6k"):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, f"SHADER_{entry}",
        metal_source=METAL_PACKED_DIR / "decode_gguf_embedding.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
    )

KERNEL_REGISTRY["down_residual_add_q4k"] = replace(
    KERNEL_REGISTRY["down_residual_add"],
    kernel_id="down_residual_add_q4k",
    metal_entry="q4k_down_res",
    vulkan_define="SHADER_down_residual_add_q4k",
)

KERNEL_REGISTRY["down_residual_add_q5k"] = replace(
    KERNEL_REGISTRY["down_residual_add"],
    kernel_id="down_residual_add_q5k",
    metal_entry="q5k_down_res",
    vulkan_define="SHADER_down_residual_add_q5k",
)

for entry, threads, bindings, push in (
    ("q35_half_check", 128, 3, 16), ("q35_conv", 128, 3, 16), ("q35_delta", 128, 6, 16),
    ("q35_delta_batch", 128, 6, 32),
    ("q35_qk", 256, 4, 32), ("q35_qk_batch", 256, 4, 48), ("q35_qk_mrope_batch", 256, 5, 48),
    ("q35_attention", 256, 3, 32),
    ("q35_attention_tile", 32, 3, 32), ("q35_attention_merge", 256, 3, 32),
    ("q35_attention_tile_batch", 32, 3, 48), ("q35_attention_merge_batch", 256, 3, 48),
    ("q35_rms_norm_f16", 256, 4, 16), ("q35_silu_mul_f16", 128, 3, 16),
    ("q35_verify_q4k", 128, 3, 32), ("q35_verify_q5k", 128, 3, 32),
    ("q35_verify_q6k", 128, 3, 32), ("q35_verify_q8_0", 128, 3, 32),
    ("q35_conv_verify", 128, 4, 32), ("q35_delta_verify", 128, 7, 32),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(threads, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "qwen35_decode.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=push,
    )

for entry, threads, bindings, push in (
    ("q3moe_qk", 128, 4, 32), ("q3moe_qk_batch", 128, 4, 48),
    ("q3moe_attention_tile", 32, 3, 32), ("q3moe_attention_merge", 128, 2, 32),
    ("q3moe_attention_tile_batch", 32, 3, 48), ("q3moe_attention_merge_batch", 128, 2, 48),
    ("q3moe_router_topk", 128, 6, 32),
    ("q3moe_norm_router", 128, 5, 32), ("q3moe_topk_softmax", 128, 3, 32),
    ("q3moe_topk_sigmoid_bias", 128, 4, 32),
    ("q3moe_fgu_q4k", 128, 5, 32), ("q3moe_fgu_q5k", 128, 5, 32), ("q3moe_fgu_q6k", 128, 5, 32),
    ("q3moe_down_res_q4k", 128, 5, 32), ("q3moe_down_res_q5k", 128, 5, 32), ("q3moe_down_res_q6k", 128, 5, 32),
    ("q3moe_down_res_q8_0", 128, 5, 32), ("q3moe_down_res_q5_0", 128, 5, 32),
    ("q3moe_shexp_fgu_q4k", 128, 4, 32),
    ("q3moe_shexp_down_q8_0", 128, 3, 32), ("q3moe_shexp_down_q5_0", 128, 3, 32),
    ("q3moe_post_norm_res", 128, 3, 16),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(threads, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "qwen3moe_decode.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=push,
    )

for entry, threads, bindings, push in (
    ("vision_layernorm", 256, 4, 16),
    ("vision_bf16_gemm", 128, 4, 16),
    ("vision_f32_gemm", 128, 4, 16),
    ("vision_add_pos_embd", 256, 2, 32),
    ("vision_2d_rope", 128, 1, 32),
    ("vision_bidir_attn", 128, 2, 16),
    ("vision_gelu", 128, 1, 16),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(threads, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "qwen_vision.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=push,
    )

for entry, bindings, push in (
    ("q3moe_build_expert_map", 3, 16),
    ("q3moe_fgu_tensor_q4k", 5, 32),
    ("q3moe_fgu_tensor_q5k", 5, 32),
    ("q3moe_fgu_tensor_q6k", 5, 32),
    ("q3moe_down_tensor_q4k", 5, 32),
    ("q3moe_down_tensor_q5k", 5, 32),
    ("q3moe_down_tensor_q6k", 5, 32),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(128, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "q3moe_tensor_prefill.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=push,
    )

for entry, threads, bindings, push in (
    ("ink_embed_q8_0", 128, 4, 16),
    ("ink_mix", 128, 3, 48),
    ("ink_mix_norm", 128, 4, 48),
    ("ink_ctrl_down", 128, 4, 32),
    ("ink_ctrl_mix", 128, 6, 32),
    ("ink_ctrl_down3", 128, 6, 32),
    ("ink_ctrl_mix3", 128, 10, 32),
    ("ink_rms_norm", 128, 3, 16),
    ("ink_rms_norm3", 128, 5, 32),
    ("ink_conv_step", 128, 5, 32),
    ("ink_kv_conv_step", 128, 9, 32),
    ("ink_post_conv_stream", 128, 4, 32),
    ("ink_qkv_prep", 128, 7, 48),
    ("ink_rel_table", 128, 4, 16),
    ("ink_attention_tile", 32, 4, 32),
    ("ink_attention_merge", 128, 3, 32),
    ("ink_gate_mul", 128, 2, 16),
    ("ink_router_topk", 128, 5, 32),
    ("ink_fgu_iq4nl", 128, 4, 32),
    ("ink_fgu_q8_0", 128, 4, 32),
    ("ink_down_iq4nl", 128, 5, 32),
    ("ink_down_q8_0", 128, 5, 32),
    ("ink_stream_op", 128, 2, 16),
    ("ink_softcap", 128, 1, 16),
    ("ink_dense_gemv_iq4nl", 128, 3, 32),
    ("ink_dense_gemv_q8_0", 128, 3, 32),
    ("ink_proj3_q8_0", 128, 7, 32),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(threads, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "inkling2_decode.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE.parent / "inkling2_vulkan.comp",
        push_bytes=push,
    )

for entry, threads, bindings, push in (
    ("ink_embed_q8_0_b", 128, 4, 16),
    ("ink_mix_b", 128, 3, 48),
    ("ink_mix_norm_b", 128, 4, 48),
    ("ink_ctrl_down_b", 128, 4, 32),
    ("ink_ctrl_mix_b", 128, 6, 32),
    ("ink_ctrl_down3_b", 128, 6, 32),
    ("ink_ctrl_mix3_b", 128, 10, 32),
    ("ink_rms_norm_b", 128, 3, 16),
    ("ink_rms_norm3_b", 128, 5, 32),
    ("ink_gemm_q8_0", 128, 3, 32),
    ("ink_gemm_q8_0_t32", 128, 3, 32),
    ("ink_kv_conv_b", 128, 9, 32),
    ("ink_post_conv_stream_b", 128, 4, 32),
    ("ink_moe_reduce_conv_stream_b", 128, 4, 32),
    ("ink_qkv_prep_b", 128, 7, 48),
    ("ink_attn_b", 32, 7, 48),
    ("ink_router_topk_b", 128, 5, 32),
    ("ink_fgu_iq4nl_b", 128, 4, 32),
    ("ink_fgu_q8_0_b", 128, 4, 32),
    ("ink_down_iq4nl_b", 128, 5, 32),
    ("ink_down_q8_0_b", 128, 5, 32),
    ("ink_stream_op_b", 128, 2, 16),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(threads, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "inkling2_prefill.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE.parent / "inkling2_prefill_vulkan.comp",
        push_bytes=push,
    )

for entry, threads, bindings, push in (
    ("muse_embed_nvfp4", 128, 5, 16),
    ("muse_rms_norm_bf16", 128, 3, 16),
    ("muse_rms_norm_add_bf16", 128, 3, 16),
    ("muse_matvec_nvfp4", 128, 5, 16),
    ("muse_gemm_nvfp4", 128, 5, 16),
    ("muse_gemm_sg_nvfp4", 128, 5, 16),
    ("muse_mlp_gate_up_swiglu_nvfp4", 128, 8, 16),
    ("muse_mlp_gate_up_swiglu_gemm_nvfp4", 128, 8, 16),
    ("muse_mlp_gate_up_swiglu_sg_nvfp4", 128, 8, 16),
    ("muse_qkvg_nvfp4", 128, 17, 16),
    ("muse_qkv_prep", 128, 5, 48),
    ("muse_attn_gated", 128, 5, 32),
    ("muse_swiglu", 128, 3, 16),
    ("muse_logit_scale_softcap", 128, 1, 16),
    ("muse_argmax", 256, 2, 16),
    ("muse_tap_copy", 256, 2, 16),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(threads, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "muse_glimmer_nvfp4.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE.parent / "muse_glimmer_nvfp4.comp",
        push_bytes=push,
    )

for entry, bindings in (
    ("muse_gemm_tensor_nvfp4", 5),
    ("muse_gemm_tensor_nvfp4_b8", 5),
    ("muse_mlp_gate_up_swiglu_tensor_nvfp4", 8),
    ("muse_mlp_gate_up_swiglu_tensor_nvfp4_b8", 8),
    ("df_bf16_gemm_tensor", 3),
):
    KERNEL_REGISTRY[entry] = KernelSpec(
        entry, entry, "SHADER_" + entry, metal_threads=(128, 1, 1),
        vulkan_bindings=("storage",) * bindings,
        metal_source=METAL_PACKED_DIR / "muse_tensor_nvfp4.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE.parent / "muse_glimmer_nvfp4.comp",
        push_bytes=16,
    )

KERNEL_REGISTRY["muse_mxfp8_gemm"] = KernelSpec(
    "muse_mxfp8_gemm",
    "muse_mxfp8_gemm",
    "SHADER_muse_mxfp8_gemm",
    metal_threads=(128, 1, 1),
    vulkan_bindings=("storage",) * 5,
    metal_source=METAL_PACKED_DIR / "muse_vision_mxfp8.metal",
    vulkan_source=VULKAN_QWEN35_SOURCE.parent / "muse_glimmer_nvfp4.comp",
    push_bytes=16,
)

KERNEL_REGISTRY["q35_prefill_q4k"] = KernelSpec(
    "q35_prefill_q4k", "q35_prefill_q4k", "SHADER_q35_prefill_q4k",
    metal_threads=(128, 1, 1), vulkan_bindings=("storage",) * 3,
    metal_source=METAL_PACKED_DIR / "qwen35_prefill_q4k.metal", push_bytes=32,
)

for _tensor_entry in (
    "q35_tensor_q4k",
    "q35_tensor_q5k",
    "q35_tensor_q6k",
    "q35_tensor_q8_0",
    "q35_tensor64_q4k",
    "q35_tensor64_q5k",
    "q35_tensor64_q6k",
    "q35_tensor64_q8_0",
    "q35_tensor128_q4k",
    "q35_tensor128_q5k",
    "q35_tensor128_q6k",
    "q35_tensor128_q8_0",
):
    KERNEL_REGISTRY[_tensor_entry] = KernelSpec(
        _tensor_entry,
        _tensor_entry,
        "SHADER_" + _tensor_entry,
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage",) * 3,
        metal_source=METAL_PACKED_DIR / "q35_tensor_q4k.metal",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=32,
    )

DENSE_GEMV = {}
for kind in ("IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q4_0", "BF16", "F32"):
    kernel_id = f"gemv_{kind}"
    DENSE_GEMV[kind] = kernel_id
    KERNEL_REGISTRY[kernel_id] = KernelSpec(
        kernel_id,
        kernel_id,
        f"SHADER_{kernel_id}",
        vulkan_source=VULKAN_QWEN35_SOURCE,
        push_bytes=32,
    )
DENSE_GEMV["IQ4_NL"] = "ink_dense_gemv_iq4nl"


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return hashlib.sha256(str(path).encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cache_key(
    kernel_id: str,
    target: str,
    source_hash: str,
    spec_constants: Mapping[str, int],
) -> str:
    items = ",".join(f"{k}={v}" for k, v in sorted(spec_constants.items()))
    raw = f"{target}:{kernel_id}:{source_hash}:{items}".encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def compile_vulkan_spirv_words(
    source_path: Path,
    define: str,
    spec_constants: Mapping[str, int] | None = None,
) -> list[int] | None:
    """Compile one Vulkan compute shader variant via glslc if available."""
    glslc = shutil.which("glslc")
    if not glslc or not source_path.is_file():
        return None
    cmd = [
        glslc,
        "-fshader-stage=compute",
        "--target-env=vulkan1.1",
        "-O",
        f"-D{define}=1",
    ]
    for k, v in sorted((spec_constants or {}).items()):
        cmd.append(f"-D{k}={int(v)}")
    with tempfile.NamedTemporaryFile(suffix=".spv", delete=True) as out:
        cmd.extend([str(source_path), "-o", out.name])
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode != 0:
            return None
        raw = Path(out.name).read_bytes()
    if len(raw) % 4 != 0:
        return None
    return [
        int.from_bytes(raw[i : i + 4], "little") for i in range(0, len(raw), 4)
    ]


def resolve_kernel(
    kernel_id: str,
    *,
    target: str,
    spec_constants: Mapping[str, int] | None = None,
    compile_spirv: bool = False,
) -> dict[str, Any]:
    """Resolve one symbolic kernel ID into a backend-specific shader descriptor."""
    if kernel_id not in KERNEL_REGISTRY:
        raise KeyError(f"Unknown symbolic kernel: {kernel_id}")
    spec = KERNEL_REGISTRY[kernel_id]
    consts = {str(k): int(v) for k, v in (spec_constants or {}).items()}

    if target == "metal":
        src_hash = _file_sha256(spec.metal_source)
        return {
            "kernel": kernel_id,
            "entry": spec.metal_entry,
            "sourceFile": str(spec.metal_source.name),
            "sourceSha256": src_hash,
            "cacheKey": _cache_key(kernel_id, "metal", src_hash, consts),
            "threads": list(spec.metal_threads),
            "sizes": [],
            "scratch": [],
            "pushBytes": spec.push_bytes,
            "specConstants": consts,
        }

    if target == "vulkan":
        src_hash = _file_sha256(spec.vulkan_source)
        out: dict[str, Any] = {
            "kernel": kernel_id,
            "entry": "main",
            "define": spec.vulkan_define,
            "sourceFile": str(spec.vulkan_source.name),
            "sourceSha256": src_hash,
            "cacheKey": _cache_key(kernel_id, "vulkan", src_hash, consts),
            "bindings": list(spec.vulkan_bindings),
            "pushBytes": spec.push_bytes,
            "specConstants": consts,
        }
        if compile_spirv:
            words = compile_vulkan_spirv_words(
                spec.vulkan_source, spec.vulkan_define, consts
            )
            if words is not None:
                out["spirv"] = words
        return out

    if target == "webgpu":
        wgsl_name = WGSL_KERNEL_FILES.get(kernel_id, "norm.wgsl")
        wgsl_path = WGSL_PACKED_DIR / wgsl_name
        src_hash = _file_sha256(wgsl_path)
        return {
            "kernel": kernel_id,
            "entry": "main",
            "sourceFile": wgsl_name,
            "sourceSha256": src_hash,
            "cacheKey": _cache_key(kernel_id, "webgpu", src_hash, consts),
            "workgroup": list(spec.metal_threads),
            "bindings": list(spec.vulkan_bindings),
            "pushBytes": spec.push_bytes,
            "specConstants": consts,
        }

    raise ValueError(
        f"Unsupported link target: {target!r} (expected 'metal', 'vulkan', or 'webgpu')"
    )


def link_stage_image(
    image: Mapping[str, Any],
    *,
    target: str,
    spec_constants: Mapping[str, int] | None = None,
    compile_spirv: bool = False,
) -> dict[str, Any]:
    """Link a portable Stage Image IR v2 to concrete Metal, Vulkan, or WebGPU descriptors."""
    if target not in ("metal", "vulkan", "webgpu"):
        raise ValueError(f"Unsupported link target: {target!r}")
    linked = copy.deepcopy(dict(image))
    cfg = (linked.get("manifest") or {}).get("config") or {}
    default_consts = {
        "D": int(cfg.get("hidden", 2048)),
        "H": int(cfg.get("heads", 16)),
        "K": int(cfg.get("top_k", 8)),
        "SUBGROUP_SIZE": 32 if target in ("metal", "webgpu") else 64,
    }
    if spec_constants:
        default_consts.update({str(k): int(v) for k, v in spec_constants.items()})

    resolved_shaders = []
    for shader in linked.get("shaders", []):
        if isinstance(shader, dict) and "kernel" in shader:
            resolved_shaders.append(
                resolve_kernel(
                    shader["kernel"],
                    target=target,
                    spec_constants=default_consts,
                    compile_spirv=compile_spirv,
                )
            )
        else:
            resolved_shaders.append(shader)

    if target == "metal":
        sources = {}
        for shader in resolved_shaders:
            spec = KERNEL_REGISTRY.get(shader.get("kernel"))
            if spec and spec.metal_source.name not in sources:
                path = spec.metal_source
                source = path.read_text()
                if path == METAL_QWEN4_SOURCE:
                    moe = "qwen4_metal_moe.metal"
                    tables = "qwen4_metal_iq_tables.h"
                    source = source.replace(f'#include "{moe}"', (path.parent / moe).read_text())
                    source = source.replace(f'#include "{tables}"', (path.parent / tables).read_text())
                sources[path.name] = source
        linked["metalSources"] = sources
    elif target == "webgpu":
        wgsl_sources: dict[str, str] = {}
        for shader in resolved_shaders:
            fname = shader.get("sourceFile")
            if fname and fname not in wgsl_sources:
                path = WGSL_PACKED_DIR / fname
                if path.is_file():
                    wgsl_sources[fname] = path.read_text(encoding="utf-8")
        linked["wgslSources"] = wgsl_sources

    linked["target"] = f"{target}-ir-v2"
    linked["shaders"] = resolved_shaders
    linked["kernelLibrary"] = {
        "backend": target,
        "specConstants": default_consts,
        "cacheDir": "~/.cache/ygaraty/webgpu" if target == "webgpu" else "~/.cache/ygaraty/native",
    }
    validate_stage_image(linked)
    return linked
