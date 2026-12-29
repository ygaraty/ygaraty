"""Op-registry StageImageV2 lowerer with real ArenaPlan buffer aliasing.

Instead of per-model or monolithic lowerers, each ShapeTape op registers an
independent lowerer via `@register_op_lowerer(...)`. `lower_registered_tape()`
runs `allocate_arena(tape)` first, materializes only the minimal set of aliased
`arena_slot_*` buffers + pinned persistent `states`, and binds every op's
inputs and outputs directly to its arena-assigned buffer.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..graph.shapes import ShapeTape
from .arena import ArenaPlan, allocate_arena
from .stage_ir import StageImageV2Builder, _ceildiv

OpLowerer = Callable[["LoweringContext", Any], None]

_OP_LOWERERS: dict[str, OpLowerer] = {}


def register_op_lowerer(*ops: str) -> Callable[[OpLowerer], OpLowerer]:
    """Register a lowering function for one or more ShapeTape op names."""

    def _decorator(fn: OpLowerer) -> OpLowerer:
        for op in ops:
            _OP_LOWERERS[op] = fn
        return fn

    return _decorator


def get_op_lowerer(op: str) -> OpLowerer | None:
    return _OP_LOWERERS.get(op)


def list_registered_ops() -> tuple[str, ...]:
    return tuple(sorted(_OP_LOWERERS))


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


@dataclass
class LoweringContext:
    """Shared state passed to op lowerers during op-registry StageImageV2 lowering."""

    tape: ShapeTape
    manifest: Mapping[str, Any]
    builder: StageImageV2Builder
    arena_plan: ArenaPlan
    program: list[dict[str, Any]]
    context: int
    hidden: int
    vocab: int
    slot_buffers: dict[int, str] = field(default_factory=dict)
    node_buffers: dict[str, str] = field(default_factory=dict)

    def output_buffer(self, node_id: str, *, fallback: str = "x") -> str:
        """Return the concrete StageImageV2 buffer name for `node_id` (aliased arena slot)."""
        if node_id in self.node_buffers:
            return self.node_buffers[node_id]
        assign = self.arena_plan.assignments.get(node_id)
        if assign is not None and assign.slot_id in self.slot_buffers:
            buf = self.slot_buffers[assign.slot_id]
            self.node_buffers[node_id] = buf
            return buf
        self.node_buffers[node_id] = fallback
        return fallback

    def input_buffer(self, ref_id: str, *, fallback: str = "x") -> str:
        """Resolve an input node/state reference to its concrete StageImageV2 buffer name."""
        if ref_id in self.node_buffers:
            return self.node_buffers[ref_id]
        if ref_id in self.builder.names:
            return ref_id
        assign = self.arena_plan.assignments.get(ref_id)
        if assign is not None and assign.slot_id in self.slot_buffers:
            return self.slot_buffers[assign.slot_id]
        return fallback

    def gguf(self, buf_name: str, tensor_name: str | None) -> str | None:
        tensors = self.manifest.get("tensors") or {}
        if not tensor_name or tensor_name not in tensors:
            return None
        if buf_name in self.builder.names:
            return buf_name
        meta = tensors[tensor_name]
        paths = self.manifest.get("paths") or ("model.gguf",)
        shard = int(meta.get("shard", 0))
        shard_path = str(paths[shard] if shard < len(paths) else paths[0])
        self.builder.gguf_buffer(
            buf_name,
            shard=shard,
            path=shard_path,
            tensor=tensor_name,
            offset=int(meta.get("offset", 0)),
            length=int(meta["nbytes"]),
            quant=str(meta.get("kind", meta.get("dtype", "F32"))),
        )
        return buf_name


# ---------------------------------------------------------------------------
# Built-in composable op lowerers
# ---------------------------------------------------------------------------


@register_op_lowerer("input_tokens")
def _lower_input_tokens(ctx: LoweringContext, node: Any) -> None:
    ctx.node_buffers[node.id] = "ids"


@register_op_lowerer("input_hidden")
def _lower_input_hidden(ctx: LoweringContext, node: Any) -> None:
    ctx.node_buffers[node.id] = "x"


@register_op_lowerer("embedding")
def _lower_embedding(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    out = ctx.output_buffer(node.id)
    inp = ctx.input_buffer(node.inputs[0], fallback="ids") if node.inputs else "ids"
    w = ctx.gguf("w_embed", a.get("weight"))
    bufs = [inp, w, out] if w else [inp, out]
    ctx.builder.emit_dispatch(
        "op_embed",
        bufs,
        (_ceildiv(ctx.hidden, 256), 1, 1),
        push=[ctx.hidden, ctx.vocab, 0, 0],
    )


@register_op_lowerer("rms_norm")
def _lower_rms_norm(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    inp = ctx.input_buffer(node.inputs[0])
    out = ctx.output_buffer(node.id)
    w = ctx.gguf(f"w_{node.id}", a.get("weight"))
    bufs = [inp, w, out] if w else [inp, out]
    eps_bits = _f32_bits(float(a.get("eps", 1e-6)))
    ctx.builder.emit_dispatch(
        "op_rms_norm",
        bufs,
        (1, 1, 1),
        push=[int(a.get("layer", 0)), ctx.hidden, eps_bits, 0],
    )


@register_op_lowerer("matmul", "nvfp4_matmul")
def _lower_matmul(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    inp = ctx.input_buffer(node.inputs[0])
    out = "logits" if a.get("role") == "lm_head" else ctx.output_buffer(node.id)
    ctx.node_buffers[node.id] = out
    w = ctx.gguf(f"w_{node.id}", a.get("weight"))
    bufs = [inp, w, out] if w else [inp, out]
    out_dim = int(node.shape[-1])
    in_dim = int(a.get("hidden", ctx.hidden))
    kernel = "op_nvfp4_matmul" if node.op == "nvfp4_matmul" else "op_matmul"
    ctx.builder.emit_dispatch(
        kernel,
        bufs,
        (_ceildiv(out_dim, 64), 1, 1),
        push=[out_dim, in_dim, int(a.get("layer", 0)), 0],
    )


@register_op_lowerer("gqa_attn", "gated_attn", "nope_attn")
def _lower_attention(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    out = ctx.output_buffer(node.id)
    in_bufs = [ctx.input_buffer(ref) for ref in node.inputs]
    in_bufs.append(out)
    out_dim = int(node.shape[-1])
    ctx.builder.emit_dispatch(
        f"op_{node.op}",
        in_bufs,
        (_ceildiv(out_dim, 128), 1, 1),
        push=[int(a.get("layer", 0)), 0, ctx.context, out_dim],
        push_patches=[(1, "position")],
    )


@register_op_lowerer("swiglu", "residual_add", "loop_embed_inject", "loop_mix")
def _lower_elementwise_or_mix(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    out = ctx.output_buffer(node.id)
    in_bufs = [ctx.input_buffer(ref) for ref in node.inputs]
    in_bufs.append(out)
    dim = int(node.shape[-1])
    ctx.builder.emit_dispatch(
        f"op_{node.op}",
        in_bufs,
        (_ceildiv(dim, 128), 1, 1),
        push=[int(a.get("layer", a.get("pass", 0))), dim, 0, 0],
    )


@register_op_lowerer("moe_route", "moe_matmul")
def _lower_moe_op(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    out = ctx.output_buffer(node.id)
    in_bufs = [ctx.input_buffer(ref) for ref in node.inputs]
    in_bufs.append(out)
    dim = int(node.shape[-1])
    ctx.builder.emit_dispatch(
        f"op_{node.op}",
        in_bufs,
        (_ceildiv(dim, 64), 1, 1),
        push=[int(a.get("layer", 0)), dim, int(a.get("top_k", 1)), 0],
    )


@register_op_lowerer("logit_softcap")
def _lower_logit_softcap(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    inp = ctx.input_buffer(node.inputs[0], fallback="logits")
    ctx.node_buffers[node.id] = "logits"
    cap_bits = _f32_bits(float(a.get("cap", 20.0)))
    ctx.builder.emit_dispatch(
        "op_logit_softcap",
        [inp, "logits"],
        (_ceildiv(max(1, ctx.vocab), 256), 1, 1),
        push=[ctx.vocab, cap_bits, 0, 0],
    )


@register_op_lowerer("sample")
def _lower_sample(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    inp = ctx.input_buffer(node.inputs[0], fallback="logits")
    ctx.node_buffers[node.id] = "token"
    ctx.builder.emit_sample(
        inp,
        "token",
        vocab=int(a.get("vocab", ctx.vocab)),
        mode=str(a.get("mode", "top_k_top_p")),
    )


@register_op_lowerer("p2p_send", "p2p_recv", "all_reduce")
def _lower_boundary_collective(ctx: LoweringContext, node: Any) -> None:
    a = node.attrs
    out = ctx.output_buffer(node.id)
    in_bufs = [ctx.input_buffer(ref) for ref in node.inputs]
    if not in_bufs:
        in_bufs = ["x"]
    in_bufs.append(out)
    elems = max(1, math.prod(int(d) for d in node.shape))
    ctx.builder.emit_dispatch(
        f"op_{node.op}",
        in_bufs,
        (_ceildiv(elems, 256), 1, 1),
        push=[elems, int(a.get("peer", 0)), 0, 0],
    )


def can_lower_via_op_registry(tape: ShapeTape) -> bool:
    """Return True if every op on `tape` has a registered op lowerer."""
    return bool(tape.nodes) and all(n.op in _OP_LOWERERS for n in tape.nodes)


def lower_registered_tape(
    tape: ShapeTape,
    manifest: Mapping[str, Any],
    *,
    first: int = 0,
    last: int | None = None,
    context: int | None = None,
    target: str = "portable-ir-v2",
) -> dict[str, Any]:
    """Lower any `ShapeTape` whose ops are registered into a StageImageV2 with real arena aliasing."""
    cfg = manifest.get("config") or {}
    ctx_len = int(context if context is not None else cfg.get("context", 2048))
    hidden = int(cfg.get("hidden", 128))
    vocab = int(cfg.get("vocab", 0))
    total_layers = int(
        cfg.get(
            "layers",
            int(cfg.get("n_prelude", 0))
            + int(cfg.get("n_passes", 1)) * int(cfg.get("n_core", 0))
            + int(cfg.get("n_coda", 0)),
        )
        or 1
    )
    last_i = total_layers if last is None else int(last)

    builder = StageImageV2Builder(
        manifest,
        target=target,
        layers=(first, last_i),
        capacity=ctx_len,
        vocab=vocab,
    )

    # Core I/O boundary buffers
    builder.buffer("ids", 64 * 4)
    builder.buffer("x", hidden * 4)
    if vocab > 0:
        builder.buffer("logits", vocab * 4)
    builder.buffer("token", 4)

    # Pinned persistent state buffers (KV caches, DeltaNet states, etc.)
    for state_name, state_meta in getattr(tape, "states", {}).items():
        shape = state_meta["shape"] if isinstance(state_meta, dict) else state_meta
        dtype_bytes = 2 if (isinstance(state_meta, dict) and state_meta.get("dtype") in ("f16", "bf16")) else 4
        elems = max(1, math.prod(int(d) for d in shape))
        builder.buffer(state_name, elems * dtype_bytes)
        if not isinstance(state_meta, dict) or state_meta.get("reset", True):
            builder.mark_reset(state_name)

    # Allocate transient scratch arena FIRST and materialize concrete aliased slot buffers
    arena_plan = allocate_arena(tape)
    slot_buffers: dict[int, str] = {}
    slot_buffer_ids: list[int] = []
    for slot_id, sz in enumerate(arena_plan.slot_sizes):
        bname = f"arena_slot_{slot_id}"
        bid = builder.buffer(bname, sz)
        slot_buffers[slot_id] = bname
        slot_buffer_ids.append(bid)

    program: list[dict[str, Any]] = []
    builder.begin_batch(program)
    ctx = LoweringContext(
        tape=tape,
        manifest=manifest,
        builder=builder,
        arena_plan=arena_plan,
        program=program,
        context=ctx_len,
        hidden=hidden,
        vocab=vocab,
        slot_buffers=slot_buffers,
    )
    for state_name in getattr(tape, "states", {}):
        ctx.node_buffers[state_name] = state_name

    for node in tape.nodes:
        lowerer = _OP_LOWERERS.get(node.op)
        if lowerer is None:
            raise ValueError(f"No op lowerer registered for ShapeTape op {node.op!r}")
        lowerer(ctx, node)

    builder.data["programs"].append(program)
    arena_dict = arena_plan.to_dict()
    arena_dict["slotBuffers"] = slot_buffer_ids
    arena_dict["aliasedExecution"] = True
    builder.data["arena"] = arena_dict
    builder.data["tapeSummary"] = {
        "nodes": len(tape.nodes),
        "states": len(getattr(tape, "states", {})),
        "ops": sorted({n.op for n in tape.nodes}),
    }
    return builder.finish()
