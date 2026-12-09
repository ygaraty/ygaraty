"""Declarative ShapeTape inference model builder and generic Stage Image IR v2 lowering.

Proves that a full hybrid MoE + DeltaNet + QSA sparse attention + PLE +
speculative model (such as Qwen4-35B-A3B) can be expressed purely as a
``ShapeTape`` graph and lowered generically to a validated format-2 Stage Image
ready for ``kernel_registry.link_stage_image(..., target="metal" | "vulkan")``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .arena import allocate_arena
from .shapes import ShapeTape
from .stage_ir import StageImageV2Builder, _ceildiv


def build_qwen4_tape(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    context: int | None = None,
    slots: int = 1,
    mtp_drafts: int = 0,
    dflash_drafts: int = 0,
) -> ShapeTape:
    """Describe a Qwen4 stage slice [first, last) purely as a ShapeTape graph."""
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    num_layers = int(cfg["layers"])
    if not 0 <= first < last <= num_layers:
        raise ValueError(f"Invalid layer range [{first}, {last}) for {num_layers} layers")
    ctx = int(context if context is not None else cfg.get("context", 32768))
    hidden = int(cfg["hidden"])
    hc = int(cfg.get("hc", 4))
    top_k = int(cfg.get("top_k", 8))
    experts = int(cfg.get("experts", 256))
    recurrent = list(cfg["recurrent"])
    ple_layers = set(int(x) for x in cfg.get("ple_layers", ()))
    vocab = int(tensors["token_embd.weight"]["shape"][0]) if "token_embd.weight" in tensors else 0

    tape = ShapeTape()
    tokens = tape._op("input_tokens", [], (1, 1), {"capacity": ctx}, name="tokens")

    if first == 0:
        x = tape._op(
            "embedding",
            [tokens],
            (1, hidden * hc),
            {"weight": "token_embd.weight", "hidden": hidden, "hc": hc},
            name="x_embed",
        )
    else:
        x = tape._op(
            "input_hidden",
            [],
            (1, hidden * hc),
            {"hidden": hidden, "hc": hc},
            name="x_in",
        )

    for layer in range(first, last):
        prefix = f"blk.{layer}."
        if layer in ple_layers:
            x = tape._op(
                "ple_inject",
                [x, tokens],
                (1, hidden * hc),
                {"layer": layer, "hidden": hidden, "hc": hc},
                name=f"l{layer}_ple",
            )

        h = tape._op(
            "hc_mix",
            [x],
            (1, hidden),
            {"layer": layer, "hidden": hidden, "hc": hc},
            name=f"l{layer}_h",
        )

        if recurrent[layer]:
            vh = int(cfg.get("vh", 32))
            dh = int(cfg.get("dh", 128))
            state_id = tape.declare_state(
                f"delta_state_{layer}",
                (slots * vh, dh * dh),
                dtype="f32",
                layer=layer,
                kind="deltanet",
            )
            x = tape._op(
                "gated_delta",
                [x, h, state_id],
                (1, hidden * hc),
                {
                    "layer": layer,
                    "vh": vh,
                    "dh": dh,
                    "slots": slots,
                    "state": state_id,
                    "weight": prefix + "attn_qkv.weight",
                },
                name=f"l{layer}_delta",
            )
        else:
            kv_heads = int(cfg.get("kv_heads", 2))
            head_dim = int(cfg.get("head_dim", 256))
            kv_id = tape.declare_state(
                f"kv_q8_{layer}",
                (slots * ctx, kv_heads * _ceildiv(head_dim, 32) * 34 * 2),
                dtype="u8",
                layer=layer,
                kind="kv_q8",
            )
            pools = tape._op(
                "qsa_select_pools",
                [h, kv_id],
                (1, 4),
                {
                    "layer": layer,
                    "kv_heads": kv_heads,
                    "head_dim": head_dim,
                    "context": ctx,
                    "slots": slots,
                    "state": kv_id,
                    "weight": prefix + "attn_q.weight",
                },
                name=f"l{layer}_qsa_pools",
            )
            x = tape._op(
                "qsa_sparse_attention",
                [h, pools, x],
                (1, hidden * hc),
                {
                    "layer": layer,
                    "head_dim": int(cfg.get("head_dim", 256)),
                },
                name=f"l{layer}_qsa",
            )

        # Routed MoE block
        if (
            (prefix + "ffn_gate_inp.weight") in tensors
            and (prefix + "ffn_gate_exps.weight") in tensors
            and (prefix + "ffn_down_exps.weight") in tensors
        ):
            route = tape._op(
                "moe_route",
                [h],
                (1, top_k),
                {
                    "layer": layer,
                    "experts": experts,
                    "top_k": top_k,
                    "hidden": hidden,
                    "weight": prefix + "ffn_gate_inp.weight",
                },
                name=f"l{layer}_route",
            )
            fgu = tape._op(
                "moe_matmul",
                [h, route],
                (top_k, hidden),
                {
                    "layer": layer,
                    "role": "fgu",
                    "top_k": top_k,
                    "hidden": hidden,
                    "weight_gate": prefix + "ffn_gate_exps.weight",
                    "weight_up": prefix + "ffn_up_exps.weight",
                },
                name=f"l{layer}_moe_fgu",
            )
            down = tape._op(
                "moe_matmul",
                [fgu, route],
                (top_k, hidden),
                {
                    "layer": layer,
                    "role": "down",
                    "top_k": top_k,
                    "hidden": hidden,
                    "weight": prefix + "ffn_down_exps.weight",
                },
                name=f"l{layer}_moe_down",
            )
            x = tape._op(
                "moe_combine",
                [down, route, x],
                (1, hidden * hc),
                {"layer": layer, "top_k": top_k, "hidden": hidden, "hc": hc},
                name=f"l{layer}_moe_out",
            )

    if last == num_layers and vocab > 0:
        logits = tape._op(
            "matmul",
            [x],
            (1, vocab),
            {
                "role": "lm_head",
                "vocab": vocab,
                "hidden": hidden,
                "weight": "output.weight",
            },
            name="logits",
        )
        tape._op(
            "sample",
            [logits],
            (1, 1),
            {"vocab": vocab, "mode": "top_k_top_p"},
            name="next_token",
        )

    if mtp_drafts > 0 or dflash_drafts > 0:
        mode = "dflash" if dflash_drafts > 0 else "mtp"
        k = dflash_drafts if dflash_drafts > 0 else mtp_drafts
        tape._op(
            "speculative_draft",
            [x, tokens],
            (1, k),
            {"mode": mode, "draft_count": k, "hidden": hidden, "vocab": vocab},
            name="spec_draft",
        )

    return tape


def lower_tape_to_stage_ir(
    tape: ShapeTape,
    manifest: Mapping[str, Any],
    *,
    first: int,
    last: int,
    context: int | None = None,
    target: str = "portable-ir-v2",
) -> dict[str, Any]:
    """Lower any inference ShapeTape into a validated format-2 Stage Image IR."""
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    paths = [str(Path(p).name) for p in manifest.get("paths", ("model.gguf",))]
    ctx = int(context if context is not None else cfg.get("context", 32768))
    hidden = int(cfg["hidden"])
    hc = int(cfg.get("hc", 4))
    top_k = int(cfg.get("top_k", 8))
    experts = int(cfg.get("experts", 256))
    vocab = int(tensors["token_embd.weight"]["shape"][0]) if "token_embd.weight" in tensors else 0

    builder = StageImageV2Builder(
        manifest,
        target=target,
        layers=(first, last),
        capacity=ctx,
        vocab=vocab,
    )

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

    # Shared scratch buffers
    builder.buffer("ids", 64 * 4)
    builder.buffer("x", hidden * hc * 4)
    builder.buffer("h", hidden * 4)
    builder.buffer("ple_in", hidden * 4)
    builder.buffer("router_logits", experts * 4)
    builder.buffer("expert_ids", top_k * 4)
    builder.buffer("expert_weights", top_k * 4)
    builder.buffer("moe_fgu_out", top_k * hidden * 4)
    builder.buffer("moe_down_out", top_k * hidden * 4)
    builder.buffer("qsa_indirect_args", 16)
    builder.buffer("token", 4)
    if vocab > 0 and any(n.op == "sample" for n in tape.nodes):
        builder.buffer("logits", vocab * 4)

    builder.data["ids"] = builder.names["ids"]
    builder.data["x"] = builder.names["x"]
    builder.data["token"] = builder.names["token"]

    decode_program: list[dict[str, Any]] = []
    builder.begin_batch(decode_program)

    spec_node = None
    kv_by_layer: dict[int, str] = {}

    for node in tape.nodes:
        op = node.op
        a = node.attrs
        if op in ("input_tokens", "input_hidden"):
            continue
        elif op == "embedding":
            w = _gguf("w_token_embd", a.get("weight"))
            if w:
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
        elif op == "gated_delta":
            layer = a["layer"]
            state_name = f"delta_state_{layer}"
            builder.buffer(state_name, a["slots"] * a["vh"] * a["dh"] * a["dh"] * 4)
            builder.mark_reset(state_name)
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
        elif op == "matmul" and a.get("role") == "lm_head":
            w = _gguf("w_output", a.get("weight"))
            if w:
                builder.emit_dispatch(
                    "lm_head_gemv",
                    ["x", w, "logits"],
                    (_ceildiv(a["vocab"], 64), 1, 1),
                    push=[a["vocab"], a["hidden"], 0, 0],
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
    builder.data["arena"] = arena_plan.to_dict()
    builder.data["tapeSummary"] = {
        "nodes": len(tape.nodes),
        "states": len(getattr(tape, "states", {})),
        "ops": sorted({n.op for n in tape.nodes}),
    }
    return builder.finish()
