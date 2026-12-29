"""ShapeTape recipe for `aspaslabs/pascal-mini-base` (`aspas_rlm_v11`).

Describes the recurrent Mixture-of-Experts Transformer purely as a `ShapeTape`
(zero backend/Metal/HTTP code):
  - 2 dense prelude layers (`prelude.{0,1}`)
  - 4 sparse MoE core layers (`core.blocks.{0..3}`) executed `R` recurrent passes
    with `loop_embed_inject` + `loop_reinjection`
  - 2 dense coda layers (`coda.{0,1}`) + tied `embed.weight` LM head
  - `prelude + R * core + coda` logical KV states declared via `declare_state`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ygaraty.compiler.graph.shapes import ShapeTape
from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir


def build_pascal_tape(
    manifest: Mapping[str, Any],
    first: int = 0,
    last: int | None = None,
    *,
    context: int | None = None,
) -> ShapeTape:
    """Build a `ShapeTape` for a recurrent-MoE (`aspas_rlm_v11`) slice `[first, last)`."""
    cfg = manifest["config"]
    n_prelude = int(cfg.get("n_prelude", 2))
    n_core = int(cfg.get("n_core", 4))
    n_coda = int(cfg.get("n_coda", 2))
    n_passes = int(cfg.get("n_passes", 2))
    total_logical = n_prelude + n_passes * n_core + n_coda
    last = total_logical if last is None else int(last)
    if not 0 <= first < last <= total_logical:
        raise ValueError(
            f"Invalid logical layer range [{first}, {last}) for {total_logical} layers"
        )

    ctx = int(context if context is not None else cfg.get("context", 2048))
    hidden = int(cfg["hidden"])
    intermediate = int(cfg.get("intermediate", hidden * 4))
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab"])
    experts = int(cfg.get("experts", 8))
    top_k = int(cfg.get("top_k", 2))
    expert_ffn = int(cfg.get("expert_ffn", intermediate))
    global_layers = set(cfg.get("global_layers", (1, 5, 9, 11)))
    window = int(cfg.get("window", 2048))

    tape = ShapeTape()
    cur = tape.op(
        "input_tokens" if first == 0 else "input_hidden",
        [],
        (1, hidden),
        {"first": first, "last": last, "context": ctx},
        name="stage_in",
    )
    if first == 0:
        cur = tape.op(
            "embedding",
            [cur],
            (1, hidden),
            {"weight": "embed.weight", "hidden": hidden, "vocab": vocab},
            name="embed",
        )
    prelude_out = cur

    for logical_idx in range(first, last):
        is_global = logical_idx in global_layers
        kv_cap = ctx if is_global else min(ctx, window)
        kv_state = tape.declare_state(
            f"kv_logical_{logical_idx}",
            (kv_cap, kv_heads * head_dim * 2),
        )
        if logical_idx < n_prelude:
            prefix = f"prelude.{logical_idx}"
            is_moe = False
            pass_idx = 0
        elif logical_idx < n_prelude + n_passes * n_core:
            rel = logical_idx - n_prelude
            pass_idx, core_idx = divmod(rel, n_core)
            prefix = f"core.blocks.{core_idx}"
            is_moe = True
            if core_idx == 0:
                cur = tape.op(
                    "loop_embed_inject",
                    [cur, prelude_out],
                    (1, hidden),
                    {"pass": pass_idx, "logical_layer": logical_idx},
                    name=f"core_p{pass_idx}_inject",
                )
        else:
            coda_idx = logical_idx - (n_prelude + n_passes * n_core)
            prefix = f"coda.{coda_idx}"
            is_moe = False
            pass_idx = 0

        h = tape.op(
            "rms_norm",
            [cur],
            (1, hidden),
            {"layer": logical_idx, "weight": f"{prefix}.ln1.weight"},
            name=f"l{logical_idx}_ln1",
        )
        attn = tape.op(
            "gqa_attn",
            [h, kv_state],
            (1, hidden),
            {
                "layer": logical_idx,
                "prefix": prefix,
                "sliding": not is_global,
                "window": window,
            },
            name=f"l{logical_idx}_attn",
        )
        cur = tape.op(
            "residual_add",
            [cur, attn],
            (1, hidden),
            {"layer": logical_idx},
            name=f"l{logical_idx}_res1",
        )
        f_in = tape.op(
            "rms_norm",
            [cur],
            (1, hidden),
            {"layer": logical_idx, "weight": f"{prefix}.ln2.weight"},
            name=f"l{logical_idx}_ln2",
        )
        if is_moe:
            route = tape.op(
                "moe_route",
                [f_in],
                (1, top_k),
                {
                    "layer": logical_idx,
                    "pass": pass_idx,
                    "prefix": prefix,
                    "experts": experts,
                    "top_k": top_k,
                },
                name=f"l{logical_idx}_route",
            )
            fgu = tape.op(
                "moe_matmul",
                [f_in, route],
                (top_k, expert_ffn),
                {"layer": logical_idx, "role": "fgu", "prefix": prefix},
                name=f"l{logical_idx}_fgu",
            )
            ffn_out = tape.op(
                "moe_matmul",
                [fgu, route],
                (1, hidden),
                {"layer": logical_idx, "role": "down", "prefix": prefix},
                name=f"l{logical_idx}_down",
            )
        else:
            ffn_out = tape.op(
                "swiglu",
                [f_in],
                (1, hidden),
                {"layer": logical_idx, "prefix": prefix, "intermediate": intermediate},
                name=f"l{logical_idx}_ffn",
            )
        cur = tape.op(
            "residual_add",
            [cur, ffn_out],
            (1, hidden),
            {"layer": logical_idx},
            name=f"l{logical_idx}_res2",
        )
        if logical_idx == n_prelude - 1:
            prelude_out = cur

    if last == total_logical:
        cur = tape.op(
            "rms_norm",
            [cur],
            (1, hidden),
            {"layer": total_logical, "weight": "ln_f.weight"},
            name="final_norm",
        )
        cur = tape.op(
            "matmul",
            [cur],
            (1, vocab),
            {"role": "lm_head", "weight": "embed.weight", "vocab": vocab, "hidden": hidden},
            name="lm_head",
        )
        tape.op("sample", [cur], (1, 1), {"vocab": vocab}, name="sample")

    return tape


def compile_pascal_stage(
    manifest: Mapping[str, Any],
    first: int = 0,
    last: int | None = None,
    *,
    target: str = "portable-ir-v2",
    context: int | None = None,
) -> dict[str, Any]:
    """Build a Pascal `ShapeTape` and lower it via `lower_tape_to_stage_ir()`."""
    cfg = manifest["config"]
    total = (
        int(cfg.get("n_prelude", 2))
        + int(cfg.get("n_passes", 2)) * int(cfg.get("n_core", 4))
        + int(cfg.get("n_coda", 2))
    )
    last_i = total if last is None else int(last)
    tape = build_pascal_tape(manifest, first=first, last=last_i, context=context)
    ir = lower_tape_to_stage_ir(tape, manifest, first=first, last=last_i, context=context)
    if target in ("metal", "vulkan"):
        return link_stage_image(ir, target=target)
    return ir
