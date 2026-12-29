"""StageImageV2 lowerer for Vision Transformer (ViT + spatial merger) ShapeTapes."""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..arena import allocate_arena
from ..stage_ir import StageImageV2Builder, _ceildiv


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _gemm_kernel(kind: str) -> str:
    if kind == "BF16":
        return "vision_bf16_gemm"
    if kind == "F32":
        return "vision_f32_gemm"
    raise ValueError(f"Unsupported vision linear weight format for StageImageV2: {kind!r}")


def lower_vision_vit_tape(
    tape,
    manifest: Mapping[str, Any],
    *,
    max_patches: int | None = None,
) -> dict[str, Any]:
    """Lower a ViT vision encoder ShapeTape into a validated StageImageV2."""
    raw_cfg = manifest["config"]
    tensors = manifest["tensors"]
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        projector_type=raw_cfg["projector_type"],
        num_layers=int(raw_cfg["layers"]),
        hidden_size=int(raw_cfg["hidden"]),
        intermediate_size=int(raw_cfg["intermediate"]),
        num_heads=int(raw_cfg["heads"]),
        patch_size=int(raw_cfg["patch_size"]),
        spatial_merge_size=int(raw_cfg["spatial_merge_size"]),
        temporal_patch_size=int(raw_cfg["temporal_patch_size"]),
        projection_dim=int(raw_cfg["projection_dim"]),
        layer_norm_eps=float(raw_cfg.get("layer_norm_eps", 1e-6)),
    )
    max_patches = int(max_patches if max_patches is not None else raw_cfg.get("max_patches", 2304))
    patch_feat = 3 * cfg.patch_size * cfg.patch_size
    hidden = cfg.hidden_size
    ffn = cfg.intermediate_size
    merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size
    max_merged = max(1, max_patches // merge_area)
    merged_in = merge_area * hidden
    info = {"path": str(manifest["paths"][0])}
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
    image = builder.finish()
    arena_plan = allocate_arena(tape)
    arena_dict = arena_plan.to_dict()
    arena_dict["slotBuffers"] = [
        builder.buffer(f"arena_slot_{i}", sz)
        for i, sz in enumerate(arena_plan.slot_sizes)
    ]
    image["arena"] = arena_dict
    image["tapeSummary"] = {
        "nodes": len(tape.nodes),
        "states": len(getattr(tape, "states", {})),
        "ops": sorted({n.op for n in tape.nodes}),
    }
    return image
