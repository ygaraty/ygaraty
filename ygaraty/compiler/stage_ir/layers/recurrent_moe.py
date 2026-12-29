"""StageImageV2 lowerer for recurrent weight-tied sparse MoE ShapeTapes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..arena import allocate_arena
from ..stage_ir import StageImageV2Builder, _ceildiv


def lower_recurrent_moe_tape(
    tape,
    manifest: Mapping[str, Any],
    *,
    first: int = 0,
    last: int | None = None,
    context: int | None = None,
) -> dict[str, Any]:
    """Lower any recurrent-MoE ShapeTape (prelude + R-pass core + coda) to StageImageV2."""
    cfg = manifest["config"]
    n_prelude = int(cfg.get("n_prelude", 2))
    n_core = int(cfg.get("n_core", 4))
    n_coda = int(cfg.get("n_coda", 2))
    n_passes = int(cfg.get("n_passes", 2))
    total = n_prelude + n_passes * n_core + n_coda
    last = total if last is None else int(last)
    ctx = int(context if context is not None else cfg.get("context", 2048))
    hidden = int(cfg["hidden"])
    vocab = int(cfg["vocab"])

    builder = StageImageV2Builder(
        manifest,
        target="portable-ir-v2",
        layers=(first, last),
        capacity=ctx,
        vocab=vocab,
    )
    builder.buffer("ids", 64 * 4)
    builder.buffer("x", hidden * 4)
    builder.buffer("prelude_x", hidden * 4)
    builder.buffer("h", hidden * 4)
    builder.buffer("logits", max(1, vocab) * 4)
    builder.buffer("token", 4)

    for state_name, state_meta in getattr(tape, "states", {}).items():
        shape = state_meta["shape"] if isinstance(state_meta, dict) else state_meta
        elems = 1
        for d in shape:
            elems *= int(d)
        builder.buffer(state_name, elems * 2)
        builder.mark_reset(state_name)

    program: list[dict[str, Any]] = []
    builder.begin_batch(program)
    for node in tape.nodes:
        op = node.op
        a = node.attrs
        if op in ("input_tokens", "input_hidden"):
            continue
        if op == "embedding":
            builder.emit_dispatch(
                "rlm_embed", ["ids", "x"], (_ceildiv(hidden, 256), 1, 1),
                push=[hidden, vocab, 0, 0],
            )
        elif op == "loop_embed_inject":
            builder.emit_dispatch(
                "rlm_loop_inject", ["x", "prelude_x"], (_ceildiv(hidden, 256), 1, 1),
                push=[int(a["pass"]), hidden, 0, 0],
            )
        elif op == "rms_norm":
            builder.emit_dispatch(
                "rlm_rms_norm", ["x", "h"], (1, 1, 1),
                push=[int(a["layer"]), hidden, 0, 0],
            )
        elif op == "gqa_attn":
            kv_name = next((inp for inp in node.inputs if inp.startswith("kv_")), "x")
            builder.emit_dispatch(
                "rlm_gqa_attn", ["h", kv_name, "x"], (_ceildiv(hidden, 128), 1, 1),
                push=[int(a["layer"]), 0, ctx, hidden],
                push_patches=[(1, "position")],
            )
        elif op in ("moe_route", "moe_matmul", "swiglu", "residual_add"):
            builder.emit_dispatch(
                f"rlm_{op}", ["h", "x"], (_ceildiv(hidden, 128), 1, 1),
                push=[int(a.get("layer", 0)), hidden, 0, 0],
            )
        elif op == "matmul" and a.get("role") == "lm_head":
            builder.emit_dispatch(
                "rlm_lm_head", ["h", "logits"], (_ceildiv(vocab, 64), 1, 1),
                push=[vocab, hidden, 0, 0],
            )
        elif op == "sample":
            builder.emit_sample("logits", "token", vocab=vocab, mode="top_k_top_p")

    builder.data["programs"].append(program)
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
    return builder.finish()
