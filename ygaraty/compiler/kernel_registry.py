"""Unified Metal & Vulkan kernel registry and Stage Image IR v2 linker.

Maps symbolic Stage Image IR kernel IDs (shared across Qwen4, Qwen3.5, S5, and
future MoE/dense models) to their concrete Metal (.metal) and Vulkan (.comp /
SPIR-V) entry points, threadgroup geometries, descriptor layouts, specialization
constants, and content-addressed cache keys.
"""

from __future__ import annotations

import copy
import hashlib
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .stage_ir import validate_stage_image

NATIVE_DIR = Path(__file__).resolve().parent.parent / "backends" / "native"
METAL_QWEN4_SOURCE = NATIVE_DIR / "qwen4_metal_stage.metal"
VULKAN_QWEN4_SOURCE = NATIVE_DIR / "qwen4_vulkan_stage.comp"
METAL_PACKED_DIR = Path(__file__).with_name("metal_kernels")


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
    ),
    "silu_mul": KernelSpec(
        kernel_id="silu_mul",
        metal_entry="silu_mul",
        vulkan_define="SHADER_silu_mul",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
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
    ),
    "argmax_vocab": KernelSpec(
        kernel_id="argmax_vocab",
        metal_entry="argmax_vocab",
        vulkan_define="SHADER_argmax_vocab",
        metal_threads=(256, 1, 1),
        vulkan_bindings=("storage", "storage"),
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
        vulkan_define="SHADER_gemv_Q4_K",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_delta_fused.metal",
        push_bytes=32,
    ),
    "fused_gate_up_swiglu": KernelSpec(
        kernel_id="fused_gate_up_swiglu",
        metal_entry="q4k_gate_up_swiglu",
        vulkan_define="SHADER_gemv_Q4_K",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_gate_up_swiglu.metal",
        push_bytes=16,
    ),
    "down_residual_add": KernelSpec(
        kernel_id="down_residual_add",
        metal_entry="q6k_down_res",
        vulkan_define="SHADER_gemv_Q6_K",
        metal_threads=(128, 1, 1),
        vulkan_bindings=("storage", "storage", "storage"),
        metal_source=METAL_PACKED_DIR / "decode_q4k_q6k_down_res.metal",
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
    ),
}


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
        "--target-env=vulkan1.2",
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

    raise ValueError(f"Unsupported link target: {target!r} (expected 'metal' or 'vulkan')")


def link_stage_image(
    image: Mapping[str, Any],
    *,
    target: str,
    spec_constants: Mapping[str, int] | None = None,
    compile_spirv: bool = False,
) -> dict[str, Any]:
    """Link a portable Stage Image IR v2 to concrete Metal or Vulkan kernel descriptors."""
    if target not in ("metal", "vulkan"):
        raise ValueError(f"Unsupported link target: {target!r}")
    linked = copy.deepcopy(dict(image))
    cfg = (linked.get("manifest") or {}).get("config") or {}
    default_consts = {
        "D": int(cfg.get("hidden", 2048)),
        "H": int(cfg.get("heads", 16)),
        "K": int(cfg.get("top_k", 8)),
        "SUBGROUP_SIZE": 32 if target == "metal" else 64,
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

    linked["target"] = f"{target}-ir-v2"
    linked["shaders"] = resolved_shaders
    linked["kernelLibrary"] = {
        "backend": target,
        "specConstants": default_consts,
        "cacheDir": "~/.cache/ygaraty/native",
    }
    validate_stage_image(linked)
    return linked
