"""Generic ShapeTape -> Stage Image IR v2 lowering pass.

Model-specific ShapeTape recipes live under ``ygaraty.models`` (for example,
``ygaraty.models.qwen.qwen4_tape.build_qwen4_tape``). This module stays
model-agnostic and lowers any inference ShapeTape to a validated format-2 Stage
Image with buffer liveness arena allocation, ready for
``kernel_registry.link_stage_image(..., target="metal" | "vulkan")``.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .arena import allocate_arena
from .kernel_registry import DENSE_GEMV
from ..graph.shapes import ShapeTape
from .stage_ir import StageImageV2Builder, _ceildiv, add_admission

__all__ = ["lower_tape_to_stage_ir"]


def lower_tape_to_stage_ir(
    tape: ShapeTape,
    manifest: Mapping[str, Any],
    *,
    first: int,
    last: int,
    context: int | None = None,
    target: str = "portable-ir-v2",
    admission: Mapping[str, Any] | None = None,
    tile_attention: bool = False,
    projection_tile: int | None = None,
    tensor_prefill: bool = False,
    verify_drafts: int = 0,
    **layer_opts: Any,
) -> dict[str, Any]:
    """Lower any inference ShapeTape into a validated format-2 Stage Image IR."""
    # Dispatch specialized layer families strictly by Tape ops (never model names).
    tape_ops = {n.op for n in tape.nodes}
    if tape_ops & {"loop_mix", "nope_attn", "loop_attention", "loop_moe"}:
        from .layers.loop_transformer import lower_loop_transformer_tape

        return lower_loop_transformer_tape(
            tape,
            manifest,
            first=first,
            last=last,
            context=context,
            admission=admission,
            sections=layer_opts.get("sections"),
        )
    if tape_ops & {"nvfp4_matmul", "gated_attn", "nvfp4_dense_block"}:
        from .layers.nvfp4_dense import lower_nvfp4_dense_tape

        return lower_nvfp4_dense_tape(
            tape,
            manifest,
            first=first,
            last=last,
            context=context,
            admission=admission,
            batch_sizes=layer_opts.get("batch_sizes", (2, 4, 8, 16, 32)),
            use_sg_gemm=bool(layer_opts.get("use_sg_gemm", False)),
            use_tensor_gemm=bool(layer_opts.get("use_tensor_gemm", False)),
            dflash_tap_layers=layer_opts.get("dflash_tap_layers", ()),
            verify_batches=layer_opts.get("verify_batches", ()),
        )
    if "loop_embed_inject" in tape_ops:
        from .layers.recurrent_moe import lower_recurrent_moe_tape

        return lower_recurrent_moe_tape(
            tape,
            manifest,
            first=first,
            last=last,
            context=context,
        )
    if tape_ops & {"vision_patch_embed", "vision_attn", "vision_spatial_merge"}:
        from .layers.vision_vit import lower_vision_vit_tape

        return lower_vision_vit_tape(
            tape,
            manifest,
            max_patches=layer_opts.get("max_patches"),
        )
    # Generic op-registry path for any custom/new ShapeTape composed from registered ops
    # (when not using the packed Qwen3.5/Qwen3-MoE/Qwen4 GGUF lowerer below).
    from .op_registry import can_lower_via_op_registry, lower_registered_tape

    if not (
        tape_ops
        & {
            "grouped_attention",
            "qwen3moe_attention",
            "qsa_sparse_attention",
            "gated_delta",
            "causal_conv1d",
            "fused_qkv_gate_ab",
            "fused_attn_qkv",
            "qwen3moe_router",
            "ple_inject",
            "hc_mix",
        }
    ) and can_lower_via_op_registry(tape):
        return lower_registered_tape(
            tape,
            manifest,
            first=first,
            last=last,
            context=context,
            target=target,
        )

    cfg = manifest["config"]
    tensors = manifest["tensors"]
    paths = [str(Path(p).name) for p in manifest.get("paths", ("model.gguf",))]
    ctx = int(context if context is not None else cfg.get("context", 32768))
    hidden = int(cfg["hidden"])
    hc = int(cfg.get("hc", 4))
    top_k = int(cfg.get("top_k", 8))
    experts = int(cfg.get("experts", 256))
    if "token_embd.weight" in tensors:
        vocab = int(tensors["token_embd.weight"]["shape"][0])
    elif "output.weight" in tensors:
        vocab = int(tensors["output.weight"]["shape"][0])
    else:
        vocab = int(cfg.get("vocab", 0))

    builder = StageImageV2Builder(
        manifest,
        target=target,
        layers=(first, last),
        capacity=ctx,
        vocab=vocab,
    )

    if admission:
        add_admission(builder, admission)

    def _gguf(buf_name: str, tensor_name: str | None) -> str | None:
        if not tensor_name or tensor_name not in tensors:
            return None
        if buf_name in builder.names:
            return buf_name
        meta = tensors[tensor_name]
        shard = int(meta.get("shard", 0))
        shard_path = paths[shard] if shard < len(paths) else paths[0]
        builder.gguf_buffer(
            buf_name,
            shard=shard,
            path=shard_path,
            tensor=tensor_name,
            offset=int(meta.get("offset", 0)),
            length=int(meta["nbytes"]),
            quant=str(meta.get("kind", "F32")),
        )
        return buf_name

    # Derive lowering capabilities strictly from Tape ops (never model family names).
    tape_ops = {n.op for n in tape.nodes}
    uses_moe_ffn = bool(
        tape_ops & {"qwen3moe_router", "qwen3moe_fgu", "qwen3moe_down_residual"}
    )
    uses_shared_expert = "qwen3moe_shexp" in tape_ops
    uses_packed_gemv = bool(
        tape_ops
        & {
            "grouped_attention",
            "qwen3moe_attention",
            "fused_qkv_gate_ab",
            "fused_attn_qkv",
            "qwen3moe_router",
            "causal_conv1d",
        }
    )
    uses_deltanet_conv = "causal_conv1d" in tape_ops
    supports_tiled_prefill = uses_packed_gemv and not uses_shared_expert
    supports_mrope_hidden = (
        "grouped_attention" in tape_ops or "causal_conv1d" in tape_ops
    ) and not uses_moe_ffn

    # Shared scratch buffers
    inter = int(cfg.get("intermediate", hidden * 3))
    builder.buffer("ids", 512 * 4)
    builder.buffer("x", hidden * hc * 4)
    builder.buffer("h", max(hidden, cfg.get("vh", 0)*cfg.get("dh", 0),
                            cfg.get("heads", 0)*cfg.get("head_dim", 0)) * 4)
    if uses_shared_expert:
        builder.buffer("mlp_out", hidden * 4)
        builder.buffer("shexp_mid", int(cfg.get("shared_ffn", hidden)) * 4)
    if not uses_moe_ffn:
        builder.buffer("mlp_act", max(inter, hidden) * 4)
        builder.buffer("mlp_up", max(inter, hidden) * 4)
    # Fused and separate projections use the same packed layout consumed by
    # convolution/attention. Offset each separate write within its layer.
    projection_slices = {}
    projection_rows = 0
    packed_roles = {"qkv", "gate", "alpha", "beta", "attn_q", "attn_k", "attn_v"}
    layer_rows = {}
    for node in tape.nodes:
        if node.op in ("fused_qkv_gate_ab", "fused_attn_qkv"):
            projection_rows = max(projection_rows, int(node.shape[-1]))
        elif node.op == "matmul" and node.attrs.get("role") in packed_roles:
            layer = node.attrs["layer"]
            offset = layer_rows.get(layer, 0)
            rows = int(node.shape[-1])
            projection_slices[node.id] = (offset * 4, rows * 4)
            layer_rows[layer] = offset + rows
            projection_rows = max(projection_rows, offset + rows)
    qkv_elems = max(projection_rows, hidden) if uses_moe_ffn else max(inter, hidden * 4, projection_rows)
    builder.buffer("qkv_buf", qkv_elems * 4)
    if not uses_moe_ffn:
        builder.buffer("ple_in", hidden * 4)
    builder.buffer("moe_h", hidden * 4)
    builder.buffer("router_logits", experts * 4)
    builder.buffer("expert_ids", top_k * 4)
    builder.buffer("expert_weights", top_k * 4)
    fgu_elems = int(cfg.get("expert_ffn", hidden)) if uses_moe_ffn else max(hidden, int(cfg.get("expert_ffn", 0)))
    builder.buffer("moe_fgu_out", top_k * fgu_elems * 4)
    if not uses_moe_ffn:
        builder.buffer("moe_down_out", top_k * hidden * 4)
        builder.buffer("qsa_indirect_args", 16)
    builder.buffer("token", 4)
    if vocab > 0 and any(n.op == "sample" for n in tape.nodes):
        builder.data["logits"] = builder.buffer("logits", vocab * 4)

    builder.data["ids"] = builder.names["ids"]
    builder.data["x"] = builder.names["x"]
    builder.data["token"] = builder.names["token"]

    decode_program: list[dict[str, Any]] = []
    builder.begin_batch(decode_program)

    spec_node = None
    kv_by_layer: dict[int, str] = {}

    body_end = None
    for node in tape.nodes:
        op = node.op
        a = node.attrs
        if op in ("input_tokens", "input_hidden"):
            continue
        elif op == "embedding":
            w = _gguf("w_token_embd", a.get("weight"))
            if uses_packed_gemv:
                meta = tensors[a["weight"]]
                embedding = {"Q4_K": "embed_q4k", "Q6_K": "embed_q6k"}.get(meta["kind"])
                if embedding is None:
                    raise ValueError(f"{a['weight']}: unsupported embedding format {meta['kind']}")
                builder.emit_dispatch(
                    embedding, ["ids", w, "x"], (_ceildiv(hidden, 128), 1, 1),
                    push=[hidden, meta["nbytes"] // vocab, 0, 0],
                )
            elif w:
                builder.emit_dispatch(
                    "embed_hc_init",
                    ["ids", w, "x"],
                    (a["hidden"], 1, 1),
                    push=[0, 1, a["hidden"], a["hc"]],
                    push_patches=[(0, "position"), (1, "seq_len")],
                )
        elif op == "ple_inject":
            builder.emit_dispatch(
                "ple_inject",
                ["x", "ple_in", "x"],
                (_ceildiv(a["hidden"], 64), 1, 1),
                push=[a["layer"], 0, a["hidden"], a["hc"]],
                push_patches=[(1, "position")],
            )
        elif op == "hc_mix":
            builder.emit_dispatch(
                "hc_mix",
                ["x", "h"],
                (_ceildiv(a["hidden"], 64), 1, 1),
                push=[a["layer"], a["hidden"], a["hc"], 0],
            )
        elif op == "rms_norm":
            if a.get("weight") == "output_norm.weight":
                body_end = len(decode_program[0]["commands"])
            layer = a["layer"]
            w = _gguf(f"w_{node.id}_norm", a.get("weight"))
            bufs = ["x", w, "h"] if w else ["x", "h"]
            eps_bits = struct.unpack("<I", struct.pack("<f", float(cfg.get("eps", 1e-6))))[0]
            builder.emit_dispatch(
                "rms_norm",
                bufs,
                (1, 1, 1),
                push=([hidden, 1, hidden, hidden, hidden, hidden, 0, eps_bits]
                      if uses_packed_gemv else [layer, a["hidden"], 0, 0]),
            )
        elif op == "fused_qkv_gate_ab":
            layer = a["layer"]
            w_qkv = _gguf(f"w_{layer}_qkv", a.get("weight_qkv"))
            w_gate = _gguf(f"w_{layer}_gate", a.get("weight_gate"))
            w_a = _gguf(f"w_{layer}_alpha", a.get("weight_alpha"))
            w_b = _gguf(f"w_{layer}_beta", a.get("weight_beta"))
            total_rows = a["conv_dim"] + a["val_dim"] + 2 * a["vh"]
            if a.get("weight_norm"):
                _qc = {"Q4_K": 0, "Q5_K": 1, "Q6_K": 2, "Q8_0": 3}
                w_norm = _gguf(f"w_{layer}_attn_norm", a.get("weight_norm"))
                kinds_mask = (
                    _qc[tensors[a["weight_qkv"]]["kind"]]
                    | (_qc[tensors[a["weight_gate"]]["kind"]] << 2)
                    | (_qc[tensors[a["weight_alpha"]]["kind"]] << 4)
                    | (_qc[tensors[a["weight_beta"]]["kind"]] << 6)
                )
                bufs = ["x", "qkv_buf"] + [w for w in (w_qkv, w_gate, w_a, w_b, w_norm) if w]
                builder.emit_dispatch(
                    "fused_norm_qkv_gate_ab",
                    bufs,
                    (_ceildiv(total_rows, 8), 1, 1),
                    push=[layer, a["hidden"], a["conv_dim"], a["val_dim"], a["vh"],
                          kinds_mask, 0, 0],
                )
            else:
                bufs = ["h", "qkv_buf"] + [w for w in (w_qkv, w_gate, w_a, w_b) if w]
                qkv_kind = tensors[a["weight_qkv"]]["kind"]
                mixed_flag = 2 if qkv_kind == "Q6_K" else int(qkv_kind == "Q5_K")
                builder.emit_dispatch(
                    "fused_qkv_gate_ab",
                    bufs,
                    (_ceildiv(total_rows, 4), 1, 1),
                    push=[layer, a["hidden"], a["conv_dim"], a["val_dim"], a["vh"],
                          mixed_flag, 0, 0],
                )
        elif op == "fused_attn_qkv":
            layer = a["layer"]
            _qc = {"Q4_K": 0, "Q5_K": 1, "Q6_K": 2, "Q8_0": 3}
            w_q = _gguf(f"w_{layer}_attn_q", a.get("weight_q"))
            w_k = _gguf(f"w_{layer}_attn_k", a.get("weight_k"))
            w_v = _gguf(f"w_{layer}_attn_v", a.get("weight_v"))
            kinds_mask = (
                _qc[tensors[a["weight_q"]]["kind"]]
                | (_qc[tensors[a["weight_k"]]["kind"]] << 2)
                | (_qc[tensors[a["weight_v"]]["kind"]] << 4)
            )
            total_rows = a["q_dim"] + 2 * a["kv_dim"]
            if a.get("weight_norm"):
                w_norm = _gguf(f"w_{layer}_attn_norm", a.get("weight_norm"))
                bufs = ["x", "qkv_buf"] + [w for w in (w_q, w_k, w_v, w_norm) if w]
                builder.emit_dispatch(
                    "fused_norm_attn_qkv",
                    bufs,
                    (_ceildiv(total_rows, 8), 1, 1),
                    push=[layer, a["hidden"], a["q_dim"], a["kv_dim"], kinds_mask, 0, 0, 0],
                )
            else:
                bufs = ["h", "qkv_buf"] + [w for w in (w_q, w_k, w_v) if w]
                builder.emit_dispatch(
                    "fused_attn_qkv",
                    bufs,
                    (_ceildiv(total_rows, 8), 1, 1),
                    push=[layer, a["hidden"], a["q_dim"], a["kv_dim"], kinds_mask, 0, 0, 0],
                )
        elif op == "causal_conv1d":
            layer = a["layer"]
            conv_name = f"conv_state_{layer}"
            if conv_name not in builder.names:
                builder.buffer(conv_name, max(1, a["kernel"] - 1) * a["conv_dim"] * 4)
                builder.mark_reset(conv_name)
            w = _gguf(f"w_{layer}_conv1d", a.get("weight"))
            bufs = ["qkv_buf", conv_name] + ([w] if w else [])
            builder.emit_dispatch(
                "q35_conv", bufs, (_ceildiv(a["conv_dim"], 128), 1, 1),
                push=[a["conv_dim"], a["kernel"], 0, 0],
            )
        elif op == "grouped_attention":
            layer = a["layer"]
            kv_name = f"kv_f16_{layer}"
            kv_dim = a["kv_heads"] * a["head_dim"]
            if kv_name not in builder.names:
                builder.buffer(kv_name, a["slots"] * a["context"] * kv_dim * 2 * 2)
                builder.mark_reset(kv_name)
            if a["head_dim"] != 256 or a["heads"] % a["kv_heads"]:
                raise ValueError("Qwen3.5 Metal attention requires 256-wide grouped heads")
            base = struct.unpack("<I", struct.pack("<f", cfg.get("rope_base", 10000000)))[0]
            args = [a["heads"], a["kv_heads"], a["head_dim"], 0,
                    cfg.get("rotary", 64), a["context"], base, 0]
            qw = _gguf(f"q_norm_{layer}", f"blk.{layer}.attn_q_norm.weight")
            kw = _gguf(f"k_norm_{layer}", f"blk.{layer}.attn_k_norm.weight")
            builder.emit_dispatch("q35_qk", ["qkv_buf", qw, kw, kv_name],
                                  (a["heads"]+a["kv_heads"], 1, 1),
                                  push=args, push_patches=[(3, "position")])
            if tile_attention and a["context"] >= 512:
                tile = 128
                tiles = _ceildiv(a["context"], tile)
                partial = "attention_partials"
                if partial not in builder.names:
                    builder.buffer(partial, a["heads"] * tiles * (a["head_dim"] + 4) * 4)
                args = [*args[:-1], tile]
                builder.emit_dispatch("q35_attention_tile", ["qkv_buf", kv_name, partial],
                                      (tiles, a["heads"], 1), push=args, push_patches=[(3, "position")],
                                      active_tile_size=tile)
                builder.emit_dispatch("q35_attention_merge", ["qkv_buf", partial, "h"],
                                      (a["heads"], 1, 1), push=args, push_patches=[(3, "position")])
            else:
                builder.emit_dispatch("q35_attention", ["qkv_buf", kv_name, "h"],
                                      (a["heads"], 1, 1), push=args, push_patches=[(3, "position")])
        elif op == "qwen3moe_attention":
            layer = a["layer"]
            kv_name = f"kv_f16_{layer}"
            kv_dim = a["kv_heads"] * a["head_dim"]
            if kv_name not in builder.names:
                builder.buffer(kv_name, a["slots"] * a["context"] * kv_dim * 2 * 2)
                builder.mark_reset(kv_name)
            if a["head_dim"] != 128 or a["heads"] % a["kv_heads"]:
                raise ValueError("Qwen3-MoE attention requires 128-wide grouped heads")
            base_bits = struct.unpack("<I", struct.pack("<f", float(cfg.get("rope_base", 10000000.0))))[0]
            tile = 128
            tiles = _ceildiv(a["context"], tile)
            partial = "attention_partials"
            if partial not in builder.names:
                builder.buffer(partial, a["heads"] * tiles * (a["head_dim"] + 4) * 4)
            qk_rotary = int(a.get("rotary", cfg.get("rotary", a["head_dim"])))
            window = int(a.get("window", 0))
            qk_args = [a["heads"], a["kv_heads"], a["head_dim"], 0,
                       qk_rotary, a["context"], base_bits, tile]
            attn_args = [a["heads"], a["kv_heads"], a["head_dim"], 0,
                         window, a["context"], base_bits, tile]
            qw = _gguf(f"q_norm_{layer}", a.get("weight_qn") or f"blk.{layer}.attn_q_norm.weight")
            kw = _gguf(f"k_norm_{layer}", a.get("weight_kn") or f"blk.{layer}.attn_k_norm.weight")
            builder.emit_dispatch("q3moe_qk", ["qkv_buf", qw, kw, kv_name],
                                  (a["heads"] + a["kv_heads"], 1, 1),
                                  push=qk_args, push_patches=[(3, "position")])
            builder.emit_dispatch("q3moe_attention_tile", ["qkv_buf", kv_name, partial],
                                  (tiles, a["heads"], 1), push=attn_args, push_patches=[(3, "position")],
                                  active_tile_size=tile)
            builder.emit_dispatch("q3moe_attention_merge", [partial, "h"],
                                  (a["heads"], 1, 1), push=attn_args, push_patches=[(3, "position")])
        elif op == "qwen3moe_router":
            layer = a["layer"]
            wn = _gguf(f"w_{layer}_ffn_norm", a.get("weight_norm"))
            wr = _gguf(f"w_{layer}_router", a.get("weight_router"))
            eps_bits = struct.unpack("<I", struct.pack("<f", float(a.get("eps", 1e-6))))[0]
            router_push = [
                a["hidden"], a["experts"], a["top_k"], 1,
                int(bool(a.get("norm_topk", True))), eps_bits, 0, 0,
            ]
            builder.emit_dispatch(
                "q3moe_norm_router",
                ["x", wn, wr, "moe_h", "router_logits"],
                (_ceildiv(a["experts"], 8), 1, 1),
                push=router_push,
            )
            if a.get("weight_bias"):
                wb = _gguf(f"w_{layer}_exp_bias", a.get("weight_bias"))
                builder.emit_dispatch(
                    "q3moe_topk_sigmoid_bias",
                    ["router_logits", wb, "expert_ids", "expert_weights"],
                    (1, 1, 1),
                    push=router_push,
                )
            else:
                builder.emit_dispatch(
                    "q3moe_topk_softmax",
                    ["router_logits", "expert_ids", "expert_weights"],
                    (1, 1, 1),
                    push=router_push,
                )
        elif op == "qwen3moe_fgu":
            layer = a["layer"]
            wg = _gguf(f"w_{layer}_gate_exps", a.get("weight_gate"))
            wu = _gguf(f"w_{layer}_up_exps", a.get("weight_up"))
            g_meta = tensors[a["weight_gate"]]
            u_meta = tensors[a["weight_up"]]
            if g_meta["kind"] != u_meta["kind"] or g_meta["kind"] not in ("Q4_K", "Q5_K", "Q6_K"):
                raise ValueError(f"Unsupported Qwen3-MoE gate/up expert formats: {g_meta['kind']}, {u_meta['kind']}")
            g_exp = g_meta["nbytes"] // a["experts"]
            u_exp = u_meta["nbytes"] // a["experts"]
            fgu_kernel = {
                "Q4_K": "q3moe_fgu_q4k",
                "Q5_K": "q3moe_fgu_q5k",
                "Q6_K": "q3moe_fgu_q6k",
            }[g_meta["kind"]]
            builder.emit_dispatch(
                fgu_kernel,
                [wg, wu, "moe_h", "expert_ids", "moe_fgu_out"],
                (_ceildiv(a["expert_ffn"], 8), a["top_k"], 1),
                push=[
                    a["hidden"], a["expert_ffn"], a["top_k"], 1,
                    g_exp // a["expert_ffn"], g_exp,
                    u_exp // a["expert_ffn"], u_exp,
                ],
            )
        elif op == "qwen3moe_down_residual":
            layer = a["layer"]
            wd = _gguf(f"w_{layer}_down_exps", a.get("weight_down"))
            d_meta = tensors[a["weight_down"]]
            if d_meta["kind"] not in ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q5_0"):
                raise ValueError(f"Unsupported MoE down expert format: {d_meta['kind']}")
            d_exp = d_meta["nbytes"] // a["experts"]
            down_kernel = {
                "Q4_K": "q3moe_down_res_q4k",
                "Q5_K": "q3moe_down_res_q5k",
                "Q6_K": "q3moe_down_res_q6k",
                "Q8_0": "q3moe_down_res_q8_0",
                "Q5_0": "q3moe_down_res_q5_0",
            }[d_meta["kind"]]
            out_buf = a.get("out_buf", "x")
            overwrite = 1 if out_buf != "x" else 0
            builder.emit_dispatch(
                down_kernel,
                [wd, "moe_fgu_out", "expert_ids", "expert_weights", out_buf],
                (_ceildiv(a["hidden"], 8), 1, 1),
                push=[
                    a["hidden"], a["expert_ffn"], a["top_k"], 1,
                    d_exp // a["hidden"], d_exp, overwrite, 0,
                ],
            )
        elif op == "qwen3moe_shexp":
            layer = a["layer"]
            wg = _gguf(f"w_{layer}_gate_shexp", a.get("weight_gate"))
            wu = _gguf(f"w_{layer}_up_shexp", a.get("weight_up"))
            wd = _gguf(f"w_{layer}_down_shexp", a.get("weight_down"))
            g_meta = tensors[a["weight_gate"]]
            u_meta = tensors[a["weight_up"]]
            d_meta = tensors[a["weight_down"]]
            if g_meta["kind"] != "Q4_K" or u_meta["kind"] != "Q4_K":
                raise ValueError(f"Unsupported shared expert gate/up format: {g_meta['kind']}, {u_meta['kind']}")
            if d_meta["kind"] not in ("Q8_0", "Q5_0"):
                raise ValueError(f"Unsupported shared expert down format: {d_meta['kind']}")
            shared_ffn = a["shared_ffn"]
            builder.emit_dispatch(
                "q3moe_shexp_fgu_q4k",
                [wg, wu, "moe_h", "shexp_mid"],
                (_ceildiv(shared_ffn, 8), 1, 1),
                push=[
                    a["hidden"], shared_ffn, 1, 1,
                    g_meta["nbytes"] // shared_ffn, g_meta["nbytes"],
                    u_meta["nbytes"] // shared_ffn, u_meta["nbytes"],
                ],
            )
            sh_down_kernel = {"Q8_0": "q3moe_shexp_down_q8_0", "Q5_0": "q3moe_shexp_down_q5_0"}[d_meta["kind"]]
            builder.emit_dispatch(
                sh_down_kernel,
                [wd, "shexp_mid", a.get("out_buf", "mlp_out")],
                (_ceildiv(a["hidden"], 8), 1, 1),
                push=[
                    a["hidden"], shared_ffn, 1, 1,
                    d_meta["nbytes"] // a["hidden"], d_meta["nbytes"], 0, 0,
                ],
            )
        elif op == "post_norm_residual":
            layer = a["layer"]
            role = a.get("role", "post_norm")
            wn = _gguf(f"w_{layer}_{role}", a.get("weight"))
            eps_bits = struct.unpack("<I", struct.pack("<f", float(a.get("eps", 1e-6))))[0]
            builder.emit_dispatch(
                "q3moe_post_norm_res",
                [a.get("src_buf", "mlp_out"), wn, "x"],
                (1, 1, 1),
                push=[a["hidden"], 1, eps_bits, 0],
            )
        elif op == "fused_gate_up_swiglu":
            layer = a["layer"]
            wg = _gguf(f"w_{layer}_ffn_gate", a.get("weight_gate"))
            wu = _gguf(f"w_{layer}_ffn_up", a.get("weight_up"))
            if a.get("weight_norm"):
                w_norm = _gguf(f"w_{layer}_mlp_norm", a.get("weight_norm"))
                bufs = [w for w in (wg, wu) if w] + ["x", "mlp_act"] + ([w_norm] if w_norm else [])
                builder.emit_dispatch(
                    "fused_norm_gate_up_swiglu",
                    bufs,
                    (_ceildiv(a["intermediate"], 8), 1, 1),
                    push=[layer, a["hidden"], a["intermediate"], 0],
                )
            else:
                bufs = [w for w in (wg, wu) if w] + ["h", "mlp_act"]
                builder.emit_dispatch(
                    "fused_gate_up_swiglu",
                    bufs,
                    (_ceildiv(a["intermediate"], 4), 1, 1),
                    push=[layer, a["hidden"], a["intermediate"], 0],
                )
        elif op == "silu_mul":
            builder.emit_dispatch(
                "silu_mul",
                ["mlp_up", "mlp_act"],
                (_ceildiv(a["intermediate"], 64), 1, 1),
                push=[a["intermediate"], 0, 0, 0],
            )
        elif op == "down_residual_add":
            layer = a["layer"]
            role = a.get("role", "down")
            w = _gguf(f"w_{layer}_{role}", a.get("weight"))
            kind = tensors[a["weight"]]["kind"]
            if kind not in ("Q4_K", "Q5_K", "Q6_K"):
                raise ValueError(f"{a['weight']}: unsupported residual projection format {kind}")
            src = "mlp_act" if role == "ffn_down" else "h"
            bufs = ([w] if w else []) + [src, "x"]
            builder.emit_dispatch(
                {"Q4_K": "down_residual_add_q4k", "Q5_K": "down_residual_add_q5k",
                 "Q6_K": "down_residual_add"}[kind],
                bufs,
                (_ceildiv(a["out_dim"], 8), 1, 1),
                push=[layer, a["in_dim"], a["out_dim"], 0],
            )
        elif op == "gated_delta":
            layer = a["layer"]
            state_name = f"delta_state_{layer}"
            builder.buffer(state_name, a["slots"] * a["vh"] * a["dh"] * a["dh"] * 4)
            builder.mark_reset(state_name)
            if uses_deltanet_conv:
                if a["dh"] != 128:
                    raise ValueError("DeltaNet conv1d kernel requires 128-wide heads")
                weights = [_gguf(f"w_{layer}_{name}", f"blk.{layer}.{name}")
                           for name in ("ssm_a", "ssm_dt.bias", "ssm_norm.weight")]
                builder.emit_dispatch("q35_delta", ["qkv_buf", state_name, *weights, "h"],
                                      (a["vh"], 1, 1), push=[cfg["kh"], a["vh"], a["dh"], 0])
                continue
            bufs = ["x", "h", state_name]
            w = _gguf(f"w_{layer}_qkv", a.get("weight"))
            if w:
                bufs.append(w)
            builder.emit_dispatch(
                "deltanet_step",
                bufs,
                (a["vh"], 1, 1),
                push=[layer, 0, 0, a["dh"]],
                push_patches=[(1, "position"), (2, "slot_idx")],
            )
        elif op == "qsa_select_pools":
            layer = a["layer"]
            kv_name = f"kv_q8_{layer}"
            q8_bytes = _ceildiv(a["head_dim"], 32) * 34
            builder.buffer(kv_name, a["slots"] * a["context"] * a["kv_heads"] * q8_bytes * 2)
            builder.mark_reset(kv_name)
            kv_by_layer[layer] = kv_name
            bufs = ["h", kv_name, "qsa_indirect_args"]
            w = _gguf(f"w_{layer}_q", a.get("weight"))
            if w:
                bufs.append(w)
            builder.emit_dispatch(
                "qsa_select_pools",
                bufs,
                (a["kv_heads"], 1, 1),
                push=[layer, 0, 0, a["context"]],
                push_patches=[(1, "position"), (2, "slot_idx")],
            )
        elif op == "qsa_sparse_attention":
            layer = a["layer"]
            kv_name = kv_by_layer[layer]
            builder.emit_indirect(
                "qsa_sparse_attn",
                ["h", kv_name, "x"],
                "qsa_indirect_args",
                push=[layer, 0, 0, a["head_dim"]],
                push_patches=[(1, "position"), (2, "slot_idx")],
            )
        elif op == "moe_route":
            layer = a["layer"]
            w = _gguf(f"w_{layer}_router", a.get("weight"))
            if w:
                builder.emit_dispatch(
                    "moe_router_topk",
                    ["h", w, "router_logits", "expert_ids", "expert_weights"],
                    (1, 1, 1),
                    push=[layer, a["experts"], a["top_k"], a["hidden"]],
                )
        elif op == "moe_matmul":
            layer = a["layer"]
            if a.get("role") == "fgu":
                wg = _gguf(f"w_{layer}_gate_exps", a.get("weight_gate"))
                wu = _gguf(f"w_{layer}_up_exps", a.get("weight_up"))
                if wg:
                    bufs = ["h", wg, "expert_ids", "moe_fgu_out"]
                    if wu:
                        bufs.insert(2, wu)
                    builder.emit_indexed_moe(
                        "moe_fgu_quant",
                        bufs,
                        "expert_ids",
                        count=a["top_k"],
                        grid=(a["top_k"], _ceildiv(a["hidden"], 64), 1),
                        push=[layer, a["top_k"], a["hidden"], 0],
                        push_patches=[(3, "expert_slot")],
                    )
            else:
                wd = _gguf(f"w_{layer}_down_exps", a.get("weight"))
                if wd:
                    builder.emit_indexed_moe(
                        "moe_down_quant",
                        ["moe_fgu_out", wd, "expert_ids", "moe_down_out"],
                        "expert_ids",
                        count=a["top_k"],
                        grid=(a["top_k"], _ceildiv(a["hidden"], 64), 1),
                        push=[layer, a["top_k"], a["hidden"], 0],
                        push_patches=[(3, "expert_slot")],
                    )
        elif op == "moe_combine":
            builder.emit_dispatch(
                "moe_combine_hc",
                ["moe_down_out", "expert_weights", "x"],
                (_ceildiv(a["hidden"], 64), 1, 1),
                push=[a["layer"], a["top_k"], a["hidden"], a["hc"]],
            )
        elif op == "matmul" and not uses_packed_gemv and a.get("role") == "lm_head":
            w = _gguf("w_output", a.get("weight"))
            if w:
                builder.emit_dispatch(
                    "lm_head_gemv", ["x", w, "logits"], (_ceildiv(a["vocab"], 64), 1, 1),
                    push=[a["vocab"], a["hidden"], 0, 0],
                )
        elif op == "matmul":
            role = a.get("role", node.id)
            weight = a["weight"]
            meta = tensors[weight]
            kind = meta["kind"]
            if kind not in DENSE_GEMV:
                raise ValueError(f"{weight}: unsupported dense projection format {kind}")
            rows, cols = meta["shape"]
            w = _gguf(f"w_{a.get('layer', 0)}_{role}", weight)
            output = {"lm_head": "logits", "ffn_gate": "mlp_up", "ffn_up": "mlp_act", "attn_out": "mlp_out"}.get(
                role, "qkv_buf"
            )
            fast_head = (
                role == "lm_head"
                and kind in ("Q6_K", "Q4_K")
                and cols <= 5120
                and cols % 256 == 0
                and node.id not in projection_slices
            )
            builder.emit_dispatch(
                DENSE_GEMV[kind],
                [w, "h", output],
                (_ceildiv(rows, 16 if fast_head else 4), 1, 1),
                slices={output: projection_slices[node.id]} if node.id in projection_slices else None,
                push=[rows, cols, meta["nbytes"] // rows, 1, 0, 0, 4 if fast_head else 0, 0],
            )
        elif op == "sample":
            builder.emit_sample(
                "logits",
                "token",
                vocab=a["vocab"],
                mode=a.get("mode", "top_k_top_p"),
            )
        elif op == "speculative_draft":
            spec_node = node
        else:
            raise ValueError(f"Unsupported inference ShapeTape op: {op!r}")

    builder.data["programs"].append(decode_program)
    has_fused = any(n.op.startswith("fused_") for n in tape.nodes)
    is_final = last == cfg["layers"]
    stage_body_end = body_end if is_final else len(decode_program[0]["commands"])
    if tensor_prefill:
        if projection_tile is not None and projection_tile not in (32, 64, 128, 256, 512):
            raise ValueError("Tensor prefill requires tile width 32, 64, 128, 256 or 512")
        if projection_tile is None:
            projection_tile = 512
    if projection_tile is not None and not (
            projection_tile in (4, 16, 32, 64, 128, 256, 512)
            and hidden in (1024, 2048, 2560, 4096, 5120) and tile_attention
            and supports_tiled_prefill and 0 <= first < last <= cfg["layers"]
            and (is_final or tensor_prefill)
            and (first == 0 or tensor_prefill)
            and stage_body_end is not None and (tensor_prefill or not has_fused)):
        raise ValueError("Projection tiles require a tiled-prefill-capable stage and width 4, 16, 32, 64, 128, 256 or 512")
    if (tensor_prefill or verify_drafts > 0) and "attention_partials" not in builder.names and cfg.get("heads"):
        tiles = _ceildiv(ctx, 128)
        head_dim = int(cfg.get("head_dim", 256))
        builder.buffer("attention_partials", int(cfg["heads"]) * tiles * (head_dim + 4) * 4)
    base_row_bytes = {
        name: builder.data["buffers"][builder.names[name]]["size"]
        for name in ("x", "h", "qkv_buf", "mlp_act", "mlp_up", "attention_partials",
                     "moe_h", "expert_ids", "expert_weights", "moe_fgu_out")
        if name in builder.names
    }
    all_cmds = list(decode_program[0]["commands"])

    if (tile_attention and supports_tiled_prefill
            and hidden in (1024, 2048, 2560, 4096, 5120)
            and 0 <= first < last <= cfg["layers"]
            and (is_final or tensor_prefill)
            and (first == 0 or projection_tile is not None)
            and stage_body_end is not None and (tensor_prefill or not has_fused)):
        from .prefill_pass import add_prefill
        add_prefill(
            builder,
            all_cmds[:stage_body_end],
            hidden,
            projection_tile,
            tensor_prefill,
            tail=all_cmds[stage_body_end:] if (tensor_prefill and is_final) else None,
        )

    # Multimodal Stage-0 hidden-state prefill injection: clone the prefill
    # program(s) (and single-token decode program) with the leading token-embedding
    # dispatch stripped and Q/K RoPE switched to 3D MRoPE (`q35_qk_mrope_batch`)
    # so callers can write pre-merged [T, hidden] embeddings + (t, h, w) positions.
    if first == 0 and supports_mrope_hidden:
        embed_kernels = {"embed_q4k", "embed_q6k"}
        mrope_buf_id = builder.buffer("mrope_pos", max(512, ctx) * 3 * 4)
        builder.data["mropePos"] = mrope_buf_id
        rotary = int(cfg.get("rotary", 64))
        half_rot = rotary // 2
        if half_rot == 32:
            sec_t, sec_h, sec_w = 11, 11, 10
        else:
            sec_t = half_rot // 3
            sec_h = half_rot // 3
            sec_w = half_rot - sec_t - sec_h
        mrope_shader_id = builder.register_shader("q35_qk_mrope_batch")
        mrope_binding_cache: dict[tuple[int, ...], int] = {}

        def _mrope_binding(orig_binding_id: int) -> int:
            _, entries = builder.data["bindings"][orig_binding_id]
            new_entries = list(entries) + [mrope_buf_id, 0, builder.data["buffers"][mrope_buf_id]["size"]]
            key = tuple(new_entries)
            if key not in mrope_binding_cache:
                mrope_binding_cache[key] = len(builder.data["bindings"])
                builder.data["bindings"].append([mrope_shader_id, new_entries])
            return mrope_binding_cache[key]

        def _strip_embed(program_batches):
            out = []
            for batch in program_batches:
                kept = []
                for cmd in batch["commands"]:
                    if isinstance(cmd, dict) and cmd.get("op") == "dispatch":
                        sh_idx = builder.data["bindings"][cmd["binding"]][0]
                        kname = builder.data["shaders"][sh_idx].get("kernel")
                        if kname in embed_kernels:
                            continue
                        if kname == "q35_qk":
                            p = list(cmd["push"])
                            new_push = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], 0, 1, sec_t, sec_h, sec_w]
                            kept.append({
                                **cmd,
                                "binding": _mrope_binding(cmd["binding"]),
                                "push": new_push,
                            })
                            continue
                        if kname == "q35_qk_batch":
                            p = list(cmd["push"])
                            p[9], p[10], p[11] = sec_t, sec_h, sec_w
                            kept.append({
                                **cmd,
                                "binding": _mrope_binding(cmd["binding"]),
                                "push": p,
                            })
                            continue
                    kept.append(cmd)
                out.append({**batch, "commands": kept})
            return out

        builder.data["programHidden"] = _strip_embed(decode_program)
        if "prefillTiles" in builder.data:
            builder.data["prefillHiddenTiles"] = {
                k: _strip_embed(v) for k, v in builder.data["prefillTiles"].items()
            }
        if "prefillFour" in builder.data:
            builder.data["prefillHiddenFour"] = _strip_embed(builder.data["prefillFour"])
        if "prefillSingle" in builder.data:
            builder.data["prefillHiddenSingle"] = _strip_embed(builder.data["prefillSingle"])

    if verify_drafts > 0:
        if not (supports_mrope_hidden and hidden in (1024, 2560, 4096, 5120)
                and 0 <= first < last <= cfg["layers"] and stage_body_end is not None):
            raise ValueError("Speculative verify_drafts requires a valid recurrent/GQA stage")
        from .prefill_pass import add_verify
        add_verify(
            builder,
            all_cmds[:stage_body_end],
            hidden,
            base_row_bytes,
            max_drafts=int(verify_drafts),
            tail=all_cmds[stage_body_end:] if is_final else None,
        )

    if spec_node is not None:
        a = spec_node.attrs
        mode = a["mode"]
        draft_k = int(a["draft_count"])
        builder.buffer("spec_accept", (draft_k + 1) * 4)
        draft_prog: list[dict[str, Any]] = []
        builder.begin_batch(draft_prog)
        builder.emit_dispatch(
            f"{mode}_draft_step",
            ["x", "ids", "token", "spec_accept"],
            (draft_k, 1, 1),
            push=[draft_k, 0, a["hidden"], a["vocab"]],
            push_patches=[(1, "position")],
        )
        builder.set_speculative(
            mode=mode,
            draft_count=draft_k,
            accept_buffer="spec_accept",
            draft_program=draft_prog,
        )

    arena_plan = allocate_arena(tape)
    arena_dict = arena_plan.to_dict()
    arena_dict["slotBuffers"] = [
        builder.buffer(f"arena_slot_{i}", sz)
        for i, sz in enumerate(arena_plan.slot_sizes)
    ]
    builder.data["arena"] = arena_dict
    builder.data["tapeSummary"] = {
        "nodes": len(tape.nodes),
        "states": len(getattr(tape, "states", {})),
        "ops": sorted({n.op for n in tape.nodes}),
    }
    recurrent_ids = [
        idx for name, idx in builder.names.items()
        if name.startswith(("conv_state_", "delta_state_"))
    ]
    if recurrent_ids:
        builder.data["recurrentStates"] = recurrent_ids
    return builder.finish()
