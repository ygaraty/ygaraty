"""Declarative ShapeTape inference recipe for Qwen4 (hybrid MoE + DeltaNet + QSA + PLE)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ygaraty.compiler.shapes import ShapeTape


def _ceildiv(x: int, y: int) -> int:
    return (x + y - 1) // y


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
    """Describe a Qwen4 stage slice [first, last) purely as a unified ShapeTape graph."""
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    num_layers = int(cfg["layers"])
    if not 0 <= first < last <= num_layers:
        raise ValueError(
            f"Invalid layer range [{first}, {last}) for {num_layers} layers"
        )
    ctx = int(context if context is not None else cfg.get("context", 32768))
    hidden = int(cfg["hidden"])
    hc = int(cfg.get("hc", 4))
    top_k = int(cfg.get("top_k", 8))
    experts = int(cfg.get("experts", 256))
    recurrent = list(cfg["recurrent"])
    ple_layers = set(int(x) for x in cfg.get("ple_layers", ()))
    vocab = (
        int(tensors["token_embd.weight"]["shape"][0])
        if "token_embd.weight" in tensors
        else 0
    )

    tape = ShapeTape()
    tokens = tape.op("input_tokens", [], (1, 1), {"capacity": ctx}, name="tokens")

    if first == 0:
        x = tape.op(
            "embedding",
            [tokens],
            (1, hidden * hc),
            {"weight": "token_embd.weight", "hidden": hidden, "hc": hc},
            name="x_embed",
        )
    else:
        x = tape.op(
            "input_hidden",
            [],
            (1, hidden * hc),
            {"hidden": hidden, "hc": hc},
            name="x_in",
        )

    for layer in range(first, last):
        prefix = f"blk.{layer}."
        if layer in ple_layers:
            x = tape.op(
                "ple_inject",
                [x, tokens],
                (1, hidden * hc),
                {"layer": layer, "hidden": hidden, "hc": hc},
                name=f"l{layer}_ple",
            )

        h = tape.op(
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
            x = tape.op(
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
            pools = tape.op(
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
            x = tape.op(
                "qsa_sparse_attention",
                [h, pools, x],
                (1, hidden * hc),
                {
                    "layer": layer,
                    "head_dim": head_dim,
                },
                name=f"l{layer}_qsa",
            )

        if (
            (prefix + "ffn_gate_inp.weight") in tensors
            and (prefix + "ffn_gate_exps.weight") in tensors
            and (prefix + "ffn_down_exps.weight") in tensors
        ):
            route = tape.op(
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
            fgu = tape.op(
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
            down = tape.op(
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
            x = tape.op(
                "moe_combine",
                [down, route, x],
                (1, hidden * hc),
                {"layer": layer, "top_k": top_k, "hidden": hidden, "hc": hc},
                name=f"l{layer}_moe_out",
            )

    if last == num_layers and vocab > 0:
        logits = tape.op(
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
        tape.op(
            "sample",
            [logits],
            (1, 1),
            {"vocab": vocab, "mode": "top_k_top_p"},
            name="next_token",
        )

    if mtp_drafts > 0 or dflash_drafts > 0:
        mode = "dflash" if dflash_drafts > 0 else "mtp"
        k = dflash_drafts if dflash_drafts > 0 else mtp_drafts
        tape.op(
            "speculative_draft",
            [x, tokens],
            (1, k),
            {"mode": mode, "draft_count": k, "hidden": hidden, "vocab": vocab},
            name="spec_draft",
        )

    return tape
