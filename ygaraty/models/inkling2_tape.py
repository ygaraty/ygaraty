"""Direct-GGUF and session StageImageV2 compiler for Inkling-2 (`inkling2_loop`)
running on Native Metal and Native Vulkan Tape contributors.

Follows `inkling2_gguf.py` (DO-95) operation-by-operation:
  - 24 physical layers, 48 visits (layers 0..5 once, 6..17 three times with rank-64
    loop controllers, 18..23 once).
  - Block attention residuals (`ink_mix`) over saved block streams + current stream.
  - Causal 4-tap depthwise convolutions (`ink_conv_step`) on K, V, and branch outputs
    (with input-dependent per-head taps on full-attention layers).
  - NoPE attention with L2-clipped Q/K/R, weightless V RMSNorm, learned relative-distance
    bias minus per-head sink, zero sink softmax logit, and FP16 KV cache.
  - Sparse MoE: sigmoid router + bias selection, top-K renormalized * expert_scale,
    fused gate/up (`IQ4_NL` or `Q8_0`) with SiTU activation, and down projection.
  - Final logit softcapping (`cap * tanh(logits / cap)`) with padded-vocab masking.
"""

from __future__ import annotations

import copy
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ygaraty.compiler.graph.shapes import ShapeTape
from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def inspect_inkling2_gguf(
    path: str | Path, *, context: int = 4096
) -> dict[str, Any]:
    """Read raw Inkling-2 GGUF headers directly into a StageImageV2 manifest."""
    from ygaraty.checkpoints import gguf_remote, inkling2_gguf

    p = Path(path).expanduser().resolve()
    expected = [p.with_name(n) for n in gguf_remote.split_names(p.name)]
    paths = expected if all(cand.is_file() for cand in expected) else [p]
    header = gguf_remote.read_split_headers(paths)
    c = inkling2_gguf.config_from_header(header)

    tensors = {
        name: {
            "shard": int(t.shard),
            "offset": int(t.offset),
            "nbytes": int(t.nbytes),
            "row_bytes": int(t.row_bytes),
            "shape": list(t.shape),
            "kind": str(t.kind),
        }
        for name, t in header.tensors.items()
    }
    cfg = {
        "family": "inkling2",
        "layers": c.layers,
        "hidden": c.hidden,
        "heads": c.heads,
        "kv_heads": c.kv_heads,
        "head_dim": c.head_dim,
        "vocab": c.vocab,
        "vocab_unpadded": c.vocab_unpadded,
        "experts": c.experts,
        "top_k": c.top_k,
        "expert_ffn": c.expert_ffn,
        "expert_scale": c.expert_scale,
        "eps": c.eps,
        "window": c.window,
        "sliding": list(c.sliding),
        "conv": c.conv,
        "res_block": c.res_block,
        "rel_dim": c.rel_dim,
        "rel_extent": c.rel_extent,
        "qk_clip": c.qk_clip,
        "rel_clip": c.rel_clip,
        "log_floor": c.log_floor,
        "log_alpha": c.log_alpha,
        "situ_beta": c.situ_beta,
        "situ_linear_beta": c.situ_linear_beta,
        "logit_cap": c.logit_cap,
        "loop_start": c.loop_start,
        "loop_end": c.loop_end,
        "passes": c.passes,
        "gate_rank": c.gate_rank,
        "context": int(context),
    }
    return {"paths": [str(item) for item in paths], "config": cfg, "tensors": tensors}



def build_inkling2_tape(
    manifest: Mapping[str, Any],
    first: int = 0,
    last: int | None = None,
    *,
    context: int | None = None,
) -> ShapeTape:
    """Build a ShapeTape describing an Inkling-2 recurrent-loop MoE slice `[first, last)`."""
    cfg = manifest["config"]
    num_layers = int(cfg["layers"])
    last = num_layers if last is None else int(last)
    if not 0 <= first < last <= num_layers:
        raise ValueError(f"Invalid layer range [{first}, {last}) for {num_layers} layers")

    ctx = int(context if context is not None else cfg.get("context", 4096))
    hidden = int(cfg["hidden"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab"])
    loop_start = int(cfg["loop_start"])
    loop_end = int(cfg["loop_end"])
    passes = int(cfg["passes"])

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
            "loop_embed",
            [cur],
            (1, hidden),
            {"weight": "token_embd.weight", "hidden": hidden, "vocab": vocab},
            name="embed",
        )

    def _emit_visit(layer: int, pass_idx: int) -> None:
        nonlocal cur
        kv_state = tape.declare_state(
            f"kv_l{layer}_p{pass_idx}",
            (ctx, kv_heads * head_dim * 2),
        )
        h = tape.op(
            "loop_mix",
            [cur],
            (1, hidden),
            {"layer": layer, "pass": pass_idx, "role": "pre_attn"},
            name=f"l{layer}_p{pass_idx}_mix1",
        )
        h = tape.op(
            "causal_conv1d",
            [h],
            (1, hidden),
            {"layer": layer, "pass": pass_idx, "conv": int(cfg.get("conv", 4))},
            name=f"l{layer}_p{pass_idx}_conv",
        )
        cur = tape.op(
            "nope_attn",
            [h, kv_state],
            (1, hidden),
            {"layer": layer, "pass": pass_idx, "hidden": hidden},
            name=f"l{layer}_p{pass_idx}_attn",
        )
        m_in = tape.op(
            "loop_mix",
            [cur],
            (1, hidden),
            {"layer": layer, "pass": pass_idx, "role": "pre_moe"},
            name=f"l{layer}_p{pass_idx}_mix2",
        )
        route = tape.op(
            "loop_moe_route",
            [m_in],
            (1, int(cfg["top_k"])),
            {"layer": layer, "pass": pass_idx, "experts": int(cfg["experts"]), "top_k": int(cfg["top_k"])},
            name=f"l{layer}_p{pass_idx}_route",
        )
        fgu = tape.op(
            "loop_moe_fgu",
            [m_in, route],
            (int(cfg["top_k"]), int(cfg["expert_ffn"])),
            {"layer": layer, "pass": pass_idx, "expert_ffn": int(cfg["expert_ffn"])},
            name=f"l{layer}_p{pass_idx}_fgu",
        )
        cur = tape.op(
            "loop_moe_down",
            [fgu, route],
            (1, hidden),
            {"layer": layer, "pass": pass_idx, "hidden": hidden},
            name=f"l{layer}_p{pass_idx}_down",
        )

    for il in range(first, min(last, loop_start)):
        _emit_visit(il, 0)
    if first <= loop_start and last >= loop_end:
        for p_idx in range(passes):
            for il in range(loop_start, loop_end):
                _emit_visit(il, p_idx)
    else:
        for il in range(max(first, loop_start), min(last, loop_end)):
            _emit_visit(il, 0)
    for il in range(max(first, loop_end), last):
        _emit_visit(il, 0)

    if last == num_layers:
        cur = tape.op(
            "loop_head",
            [cur],
            (1, vocab),
            {"hidden": hidden, "vocab": vocab},
            name="lm_head",
        )
        tape.op("sample", [cur], (1, 1), {"vocab": vocab}, name="sample")
    return tape


def lower_inkling2_to_stage_ir(
    manifest: Mapping[str, Any],
    *,
    first: int = 0,
    last: int | None = None,
    context: int | None = None,
    admission: Mapping[str, Any] | None = None,
    sections: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Build an Inkling-2 ShapeTape and lower it via the unified StageImageV2 compiler."""
    num_layers = int(manifest["config"]["layers"])
    last_i = num_layers if last is None else int(last)
    tape = build_inkling2_tape(manifest, first=first, last=last_i, context=context)
    return lower_tape_to_stage_ir(
        tape,
        manifest,
        first=first,
        last=last_i,
        context=context,
        admission=admission,
        sections=sections,
    )


def compile_inkling2_direct_stage(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    target: str = "metal",
    context: int | None = None,
    compile_spirv: bool = False,
) -> dict[str, Any]:
    """Compile a direct-GGUF Inkling-2 slice [first, last) to a linked StageImageV2."""
    portable = lower_inkling2_to_stage_ir(
        manifest,
        first=first,
        last=last,
        context=context,
    )
    if target == "portable":
        return portable
    return link_stage_image(
        portable,
        target=target,
        compile_spirv=compile_spirv,
    )
