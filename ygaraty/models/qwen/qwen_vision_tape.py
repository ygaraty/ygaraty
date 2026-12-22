"""Declarative ShapeTape recipe and StageImageV2 compiler for Qwen2.5-VL / Qwen3.5 / Qwen4 Vision Encoders.

Compiles an `mmproj-*.gguf` sidecar into a self-contained StageImageV2 (`stageRole="vision"`)
that can run co-located on Stage 0 or on a dedicated vision contributor over Metal/Vulkan.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

from ygaraty.compiler.arena import allocate_arena
from ygaraty.compiler.kernel_registry import link_stage_image
from ygaraty.compiler.shapes import ShapeTape
from ygaraty.compiler.stage_ir import StageImageV2Builder, _ceildiv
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
    """Compile an `mmproj-*.gguf` vision encoder into a distributable StageImageV2."""
    info = inspect_mmproj_gguf(mmproj_path)
    cfg: MmprojConfig = info["config"]
    tensors: dict[str, dict[str, Any]] = info["tensors"]
    tape = build_qwen_vision_tape(info, max_patches=max_patches)

    patch_feat = 3 * cfg.patch_size * cfg.patch_size
    hidden = cfg.hidden_size
    ffn = cfg.intermediate_size
    merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size
    max_merged = max(1, max_patches // merge_area)
    merged_in = merge_area * hidden

    manifest = {
        "paths": [info["path"]],
        "config": {
            "family": "qwen_vision",
            "projector_type": cfg.projector_type,
            "layers": cfg.num_layers,
            "hidden": hidden,
            "intermediate": ffn,
            "heads": cfg.num_heads,
            "patch_size": cfg.patch_size,
            "spatial_merge_size": cfg.spatial_merge_size,
            "temporal_patch_size": cfg.temporal_patch_size,
            "projection_dim": cfg.projection_dim,
            "max_patches": max_patches,
        },
        "tensors": tensors,
    }
    builder = StageImageV2Builder(
        manifest,
        layers=(0, cfg.num_layers),
        capacity=max_patches,
        vocab=0,
    )

    builder.buffer("patches_in", max_patches * patch_feat * 4)
    builder.buffer("x", max_patches * hidden * 4)
    builder.buffer("h", max_patches * hidden * 4)
    builder.buffer("qkv", max_patches * 3 * hidden * 4)
    builder.buffer("ffn_buf", max_patches * max(ffn, merged_in) * 4)
    builder.buffer("vision_out", max_merged * cfg.projection_dim * 4)
    builder.buffer("zero_bias", max(3 * hidden, ffn, merged_in, cfg.projection_dim) * 4)

    builder.data.update(
        stageRole="vision",
        input=builder.names["patches_in"],
        output=builder.names["vision_out"],
        x=builder.names["x"],
        maxPatches=max_patches,
        projectionDim=cfg.projection_dim,
    )

    gguf_file = Path(info["path"]).name

    def _gguf(tname: str) -> str:
        if tname not in builder.names:
            meta = tensors[tname]
            builder.gguf_buffer(
                tname,
                shard=0,
                path=gguf_file,
                tensor=tname,
                offset=meta["offset"],
                length=meta["nbytes"],
                quant=meta["kind"],
            )
        return tname

    program: list[dict[str, Any]] = []
    builder.begin_batch(program)

    for node in tape.nodes:
        op, a = node.op, node.attrs
        if op == "vision_input_patches":
            continue
        elif op == "vision_patch_embed":
            w0 = _gguf(a["weight"])
            b = _gguf(a["bias"]) if a.get("bias") else "zero_bias"
            flags = 2 if a.get("bias") else 0
            k0 = _gemm_kernel(tensors[a["weight"]]["kind"])
            tile0 = 32 if k0 == "vision_bf16_gemm" else 4
            builder.emit_dispatch(
                k0,
                [w0, "patches_in", b, "x"],
                (_ceildiv(hidden, tile0), _ceildiv(max_patches, tile0), 1),
                push=[max_patches, hidden, patch_feat, flags],
                push_patches=[(0, "n_patches")],
                grid_patches=[{"axis": 1, "var": "n_patches", "div": tile0}],
            )
            if a.get("weight_1"):
                w1 = _gguf(a["weight_1"])
                k1 = _gemm_kernel(tensors[a["weight_1"]]["kind"])
                tile1 = 32 if k1 == "vision_bf16_gemm" else 4
                builder.emit_dispatch(
                    k1,
                    [w1, "patches_in", "zero_bias", "x"],
                    (_ceildiv(hidden, tile1), _ceildiv(max_patches, tile1), 1),
                    push=[max_patches, hidden, patch_feat, 1],  # residual add into x
                    push_patches=[(0, "n_patches")],
                    grid_patches=[{"axis": 1, "var": "n_patches", "div": tile1}],
                )
        elif op == "vision_add_pos_embd":
            wp = _gguf(a["weight"])
            side = int(round(math.sqrt(max_patches)))
            builder.emit_dispatch(
                "vision_add_pos_embd",
                ["x", wp],
                (max_patches, 1, 1),
                push=[side, side, a["merge_size"], a["base_side"], hidden, 0, 0, 0],
                push_patches=[(0, "grid_h"), (1, "grid_w")],
                grid_patches=[{"axis": 0, "var": "n_patches"}],
            )
        elif op == "vision_norm":
            wn = _gguf(a["weight"])
            bn = _gguf(a["bias"]) if a.get("bias") else "zero_bias"
            flags = (1 if a.get("rms") else 0) | (2 if a.get("bias") else 0)
            dst = "x" if a.get("role") == "post_ln" else "h"
            builder.emit_dispatch(
                "vision_layernorm",
                ["x", wn, bn, dst],
                (max_patches, 1, 1),
                push=[max_patches, a["dim"], flags, _f32_bits(a["eps"])],
                push_patches=[(0, "n_patches")],
                grid_patches=[{"axis": 0, "var": "n_patches"}],
            )
        elif op == "vision_linear":
            wt = _gguf(a["weight"])
            bt = _gguf(a["bias"]) if a.get("bias") else "zero_bias"
            k = _gemm_kernel(tensors[a["weight"]]["kind"])
            is_merged = bool(a.get("merged"))
            rows = max_merged if is_merged else max_patches
            row_var = "n_merged" if is_merged else "n_patches"
            out_dim, in_dim = int(a["out_dim"]), int(a["in_dim"])
            flags = (1 if a.get("residual") else 0) | (2 if a.get("bias") else 0)
            role = a.get("role")
            if a.get("output"):
                src_buf, dst_buf = "ffn_buf", "vision_out"
            elif is_merged:
                src_buf, dst_buf = "x", "ffn_buf"
            elif role == "qkv":
                src_buf, dst_buf = "h", "qkv"
            elif role == "attn_out":
                src_buf, dst_buf = "h", "x"
            elif role == "ffn_up":
                src_buf, dst_buf = "h", "ffn_buf"
            else:
                src_buf, dst_buf = "ffn_buf", "x"
            tile = 32 if k == "vision_bf16_gemm" else 4
            builder.emit_dispatch(
                k,
                [wt, src_buf, bt, dst_buf],
                (_ceildiv(out_dim, tile), _ceildiv(rows, tile), 1),
                push=[rows, out_dim, in_dim, flags],
                push_patches=[(0, row_var)],
                grid_patches=[{"axis": 1, "var": row_var, "div": tile}],
            )
        elif op == "vision_2d_rope":
            side = int(round(math.sqrt(max_patches)))
            builder.emit_dispatch(
                "vision_2d_rope",
                ["qkv"],
                (2 * a["heads"], max_patches, 1),
                push=[
                    side, side, a["merge_size"], a["heads"], a["head_dim"],
                    _f32_bits(a["theta"]), 0, 0,
                ],
                push_patches=[(0, "grid_h"), (1, "grid_w")],
                grid_patches=[{"axis": 1, "var": "n_patches"}],
            )
        elif op == "vision_bidir_attn":
            scale = 1.0 / math.sqrt(a["head_dim"])
            builder.emit_dispatch(
                "vision_bidir_attn",
                ["qkv", "h"],
                (a["heads"], _ceildiv(max_patches, 32), 1),
                push=[max_patches, a["heads"], a["head_dim"], _f32_bits(scale)],
                push_patches=[(0, "n_patches")],
                grid_patches=[{"axis": 1, "var": "n_patches", "div": 32}],
            )
        elif op == "vision_gelu":
            is_merged = bool(a.get("merged"))
            rows = max_merged if is_merged else max_patches
            total = rows * int(a["dim"])
            total_var = "total_merged" if is_merged else "total_ffn"
            builder.emit_dispatch(
                "vision_gelu",
                ["ffn_buf"],
                (_ceildiv(total, 128), 1, 1),
                push=[total, 0, 0, 0],
                push_patches=[(0, total_var)],
                grid_patches=[{"axis": 0, "var": total_var, "div": 128}],
            )
        else:
            raise ValueError(f"Unsupported vision ShapeTape op: {op!r}")

    builder.data["programs"].append(program)
    builder.data["arena"] = allocate_arena(tape).to_dict()
    builder.data["tapeSummary"] = {
        "nodes": len(tape.nodes),
        "ops": sorted({n.op for n in tape.nodes}),
    }
    portable = builder.finish()
    if target == "portable":
        return portable
    return link_stage_image(portable, target=target)
