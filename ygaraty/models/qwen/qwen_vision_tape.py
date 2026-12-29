"""Declarative ShapeTape recipe and StageImageV2 compiler for Qwen2.5-VL / Qwen3.5 / Qwen4 Vision Encoders.

Compiles an `mmproj-*.gguf` sidecar into a self-contained StageImageV2 (`stageRole="vision"`)
that can run co-located on Stage 0 or on a dedicated vision contributor over Metal/Vulkan.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

from ygaraty.compiler.graph.shapes import ShapeTape
from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
from ygaraty.multimodal.mmproj import MmprojConfig, inspect_mmproj_gguf


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _gemm_kernel(kind: str) -> str:
    if kind == "BF16":
        return "vision_bf16_gemm"
    if kind == "F32":
        return "vision_f32_gemm"
    raise ValueError(f"Unsupported vision linear weight format for StageImageV2: {kind!r}")


def build_qwen_vision_tape(
    mmproj_info: dict[str, Any],
    *,
    max_patches: int = 2304,
) -> ShapeTape:
    """Describe a Qwen-VL / Qwen3.5 / Qwen4 `mmproj` vision encoder purely as a ShapeTape."""
    cfg: MmprojConfig = mmproj_info["config"]
    tensors: dict[str, dict[str, Any]] = mmproj_info["tensors"]
    if not cfg.has_vision:
        raise ValueError("mmproj manifest has no vision encoder")

    patch_feat = 3 * cfg.patch_size * cfg.patch_size
    hidden = cfg.hidden_size
    ffn = cfg.intermediate_size
    heads = cfg.num_heads
    head_dim = hidden // heads
    merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size
    max_merged = max(1, max_patches // merge_area)

    tape = ShapeTape()
    patches = tape.op(
        "vision_input_patches",
        [],
        (max_patches, patch_feat),
        {
            "max_patches": max_patches,
            "patch_size": cfg.patch_size,
            "temporal_patch_size": cfg.temporal_patch_size,
            "spatial_merge_size": cfg.spatial_merge_size,
        },
        name="patches",
    )

    x = tape.op(
        "vision_patch_embed",
        [patches],
        (max_patches, hidden),
        {
            "weight": "v.patch_embd.weight",
            "weight_1": "v.patch_embd.weight.1" if "v.patch_embd.weight.1" in tensors else None,
            "bias": "v.patch_embd.bias" if "v.patch_embd.bias" in tensors else None,
            "in_dim": patch_feat,
            "out_dim": hidden,
        },
        name="patch_embed",
    )

    if "v.position_embd.weight" in tensors:
        x = tape.op(
            "vision_add_pos_embd",
            [x],
            (max_patches, hidden),
            {
                "weight": "v.position_embd.weight",
                "base_side": int(round(math.sqrt(tensors["v.position_embd.weight"]["shape"][0]))),
                "merge_size": cfg.spatial_merge_size,
                "dim": hidden,
            },
            name="pos_embd",
        )

    for layer in range(cfg.num_layers):
        p = f"v.blk.{layer}."
        h = tape.op(
            "vision_norm",
            [x],
            (max_patches, hidden),
            {
                "layer": layer,
                "weight": p + "ln1.weight",
                "bias": p + "ln1.bias" if (p + "ln1.bias") in tensors else None,
                "rms": cfg.use_rms_norm,
                "eps": cfg.eps,
                "dim": hidden,
            },
            name=f"v{layer}_ln1",
        )
        qkv = tape.op(
            "vision_linear",
            [h],
            (max_patches, 3 * hidden),
            {
                "layer": layer,
                "role": "qkv",
                "weight": p + "attn_qkv.weight",
                "bias": p + "attn_qkv.bias" if (p + "attn_qkv.bias") in tensors else None,
                "in_dim": hidden,
                "out_dim": 3 * hidden,
                "residual": False,
            },
            name=f"v{layer}_qkv",
        )
        qkv = tape.op(
            "vision_2d_rope",
            [qkv],
            (max_patches, 3 * hidden),
            {
                "layer": layer,
                "heads": heads,
                "head_dim": head_dim,
                "merge_size": cfg.spatial_merge_size,
                "theta": 10000.0,
            },
            name=f"v{layer}_rope",
        )
        attn = tape.op(
            "vision_bidir_attn",
            [qkv],
            (max_patches, hidden),
            {"layer": layer, "heads": heads, "head_dim": head_dim},
            name=f"v{layer}_attn",
        )
        x = tape.op(
            "vision_linear",
            [attn, x],
            (max_patches, hidden),
            {
                "layer": layer,
                "role": "attn_out",
                "weight": p + "attn_out.weight",
                "bias": p + "attn_out.bias" if (p + "attn_out.bias") in tensors else None,
                "in_dim": hidden,
                "out_dim": hidden,
                "residual": True,
            },
            name=f"v{layer}_attn_out",
        )
        h2 = tape.op(
            "vision_norm",
            [x],
            (max_patches, hidden),
            {
                "layer": layer,
                "weight": p + "ln2.weight",
                "bias": p + "ln2.bias" if (p + "ln2.bias") in tensors else None,
                "rms": cfg.use_rms_norm,
                "eps": cfg.eps,
                "dim": hidden,
            },
            name=f"v{layer}_ln2",
        )
        up = tape.op(
            "vision_linear",
            [h2],
            (max_patches, ffn),
            {
                "layer": layer,
                "role": "ffn_up",
                "weight": p + "ffn_up.weight",
                "bias": p + "ffn_up.bias" if (p + "ffn_up.bias") in tensors else None,
                "in_dim": hidden,
                "out_dim": ffn,
                "residual": False,
            },
            name=f"v{layer}_ffn_up",
        )
        up = tape.op(
            "vision_gelu",
            [up],
            (max_patches, ffn),
            {"layer": layer, "dim": ffn},
            name=f"v{layer}_gelu",
        )
        x = tape.op(
            "vision_linear",
            [up, x],
            (max_patches, hidden),
            {
                "layer": layer,
                "weight": p + "ffn_down.weight",
                "bias": p + "ffn_down.bias" if (p + "ffn_down.bias") in tensors else None,
                "in_dim": ffn,
                "out_dim": hidden,
                "residual": True,
            },
            name=f"v{layer}_ffn_down",
        )

    if "v.post_ln.weight" in tensors:
        x = tape.op(
            "vision_norm",
            [x],
            (max_patches, hidden),
            {
                "role": "post_ln",
                "weight": "v.post_ln.weight",
                "bias": "v.post_ln.bias" if "v.post_ln.bias" in tensors else None,
                "rms": cfg.use_rms_norm,
                "eps": cfg.eps,
                "dim": hidden,
            },
            name="v_post_ln",
        )

    merged_in = merge_area * hidden
    mm0 = tape.op(
        "vision_linear",
        [x],
        (max_merged, merged_in),
        {
            "weight": "mm.0.weight",
            "bias": "mm.0.bias" if "mm.0.bias" in tensors else None,
            "in_dim": merged_in,
            "out_dim": merged_in,
            "residual": False,
            "merged": True,
        },
        name="mm0",
    )
    mm0 = tape.op(
        "vision_gelu",
        [mm0],
        (max_merged, merged_in),
        {"dim": merged_in, "merged": True},
        name="mm0_gelu",
    )
    tape.op(
        "vision_linear",
        [mm0],
        (max_merged, cfg.projection_dim),
        {
            "weight": "mm.2.weight",
            "bias": "mm.2.bias" if "mm.2.bias" in tensors else None,
            "in_dim": merged_in,
            "out_dim": cfg.projection_dim,
            "residual": False,
            "merged": True,
            "output": True,
        },
        name="mm2",
    )
    return tape


def compile_qwen_vision_stage(
    mmproj_path: str | Path,
    *,
    target: str = "metal",
    max_patches: int = 2304,
) -> dict[str, Any]:
    """Build a Qwen-VL vision ShapeTape and lower it via the unified StageImageV2 compiler."""
    info = inspect_mmproj_gguf(mmproj_path)
    cfg: MmprojConfig = info["config"]
    tape = build_qwen_vision_tape(info, max_patches=max_patches)
    manifest = {
        "paths": [info["path"]],
        "config": {
            "family": "qwen_vision",
            "projector_type": cfg.projector_type,
            "layers": cfg.num_layers,
            "hidden": cfg.hidden_size,
            "intermediate": cfg.intermediate_size,
            "heads": cfg.num_heads,
            "patch_size": cfg.patch_size,
            "spatial_merge_size": cfg.spatial_merge_size,
            "temporal_patch_size": cfg.temporal_patch_size,
            "projection_dim": cfg.projection_dim,
            "layer_norm_eps": cfg.layer_norm_eps,
            "max_patches": max_patches,
        },
        "tensors": info["tensors"],
    }
    image = lower_tape_to_stage_ir(
        tape,
        manifest,
        first=0,
        last=cfg.num_layers,
        max_patches=max_patches,
    )
    if target in ("metal", "vulkan"):
        return link_stage_image(image, target=target)
    return image
