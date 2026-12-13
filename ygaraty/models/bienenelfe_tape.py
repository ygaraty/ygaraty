"""Declarative ShapeTape inference recipe and direct-GGUF compiler for Aleph Alpha
Bienenelfe-1 / Bienenelfe-Mini (`bienenelfe1`, formerly `kolibri1`).

Architecture (`bienenelfe1`):
  - 50 decoder layers, hidden = 1,024; GQA with 20 Q heads, 2 KV heads, head_dim = 128,
    per-head Q/K RMSNorm.
  - Hybrid sliding-window + NoPE attention: 4 of every 5 layers use sliding-window
    attention (window = 513) with NEOX halves RoPE (theta = 2,000); every 5th layer
    uses full causal attention without RoPE (NoPE).
  - Sandwich RMSNorm: pre-norm (`attn_norm`, `ffn_norm`) and post-norm
    (`post_attention_norm`, `post_ffw_norm`) before each residual add.
  - Sparse MoE in every layer: 384 routed experts, top-6 selected by `logit + exp_probs_b`,
    weighted by unbiased `sigmoid(logit)` (no renormalization), SwiGLU width 192,
    plus one unweighted shared SwiGLU expert of width 192.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ygaraty.compiler.kernel_registry import link_stage_image
from ygaraty.compiler.shapes import ShapeTape


def inspect_bienenelfe_gguf(
    path: str | Path, *, context: int = 16384
) -> dict[str, Any]:
    """Read raw Bienenelfe-1 GGUF headers directly into a StageImageV2 manifest."""
    from ygaraty.backends.webgpu.checkpoints import gguf_remote

    p = Path(path).expanduser().resolve()
    expected = [p.with_name(n) for n in gguf_remote.split_names(p.name)]
    paths = expected if all(cand.is_file() for cand in expected) else [p]
    header = gguf_remote.read_split_headers(paths)

    arch = header.architecture()
    if arch not in ("bienenelfe1", "kolibri1"):
        raise ValueError(f"Expected bienenelfe1/kolibri1 GGUF architecture, got {arch!r}")

    layers = int(header.get("block_count"))
    hidden = int(header.get("embedding_length"))
    heads = int(header.get("attention.head_count"))
    kv_heads = int(header.get("attention.head_count_kv"))
    head_dim = int(header.get("attention.key_length") or 128)
    experts = int(header.get("expert_count"))
    top_k = int(header.get("expert_used_count"))
    expert_ffn = int(header.get("expert_feed_forward_length"))
    shared_ffn = int(header.get("expert_shared_feed_forward_length") or expert_ffn)
    window = int(header.get("attention.sliding_window") or 513)
    sliding_raw = header.get("attention.sliding_window_pattern")
    if isinstance(sliding_raw, (list, tuple)) and len(sliding_raw) == layers:
        sliding = [bool(v) for v in sliding_raw]
    else:
        sliding = [(i % 5) != 4 for i in range(layers)]
    eps = float(header.get("attention.layer_norm_rms_epsilon", 1e-6))
    rope_base = float(header.get("rope.freq_base", 2000.0))
    rotary = int(header.get("rope.dimension_count") or head_dim)
    norm_topk = bool(header.get("expert_weights_norm", False))
    tied = "output.weight" not in header.tensors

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
    vocab = int(tensors["token_embd.weight"]["shape"][0]) if "token_embd.weight" in tensors else 0

    return {
        "paths": [str(item) for item in paths],
        "config": {
            "family": "bienenelfe1",
            "layers": layers,
            "hidden": hidden,
            "intermediate": top_k * 2 * expert_ffn,
            "expert_ffn": expert_ffn,
            "shared_ffn": shared_ffn,
            "experts": experts,
            "top_k": top_k,
            "norm_topk": norm_topk,
            "hc": 1,
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "window": window,
            "sliding": sliding,
            "rope_base": rope_base,
            "rotary": rotary,
            "eps": eps,
            "vocab": vocab,
            "tied_embeddings": tied,
            "context": int(context),
            "recurrent": [False] * layers,
        },
        "tensors": tensors,
    }


def build_bienenelfe_tape(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    context: int | None = None,
    slots: int = 1,
    fold_rms_norm: bool = True,
) -> ShapeTape:
    """Describe a Bienenelfe-1 stage slice [first, last) as a ShapeTape graph."""
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    num_layers = int(cfg["layers"])
    if not 0 <= first < last <= num_layers:
        raise ValueError(f"Invalid layer range [{first}, {last}) for {num_layers} layers")

    ctx = int(context if context is not None else cfg.get("context", 16384))
    hidden = int(cfg["hidden"])
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg.get("head_dim", 128))
    experts = int(cfg["experts"])
    top_k = int(cfg["top_k"])
    expert_ffn = int(cfg["expert_ffn"])
    shared_ffn = int(cfg.get("shared_ffn", expert_ffn))
    norm_topk = bool(cfg.get("norm_topk", False))
    window = int(cfg.get("window", 513))
    sliding = list(cfg.get("sliding") or [(i % 5) != 4 for i in range(num_layers)])
    rotary = int(cfg.get("rotary", head_dim))
    eps = float(cfg.get("eps", 1e-6))

    if "token_embd.weight" in tensors:
        vocab = int(tensors["token_embd.weight"]["shape"][0])
    elif "output.weight" in tensors:
        vocab = int(tensors["output.weight"]["shape"][0])
    else:
        vocab = int(cfg.get("vocab", 128000))

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    qkv_kinds = {"Q4_K", "Q5_K", "Q6_K", "Q8_0"}

    tape = ShapeTape()
    tokens = tape.op("input_tokens", [], (1, 1), {"capacity": ctx}, name="tokens")

    if first == 0:
        x = tape.op(
            "embedding",
            [tokens],
            (1, hidden),
            {"weight": "token_embd.weight", "hidden": hidden, "hc": 1},
            name="x_embed",
        )
    else:
        x = tape.op(
            "input_hidden",
            [],
            (1, hidden),
            {"hidden": hidden, "hc": 1},
            name="x_in",
        )

    for layer in range(first, last):
        p = f"blk.{layer}."
        is_sliding = bool(sliding[layer])
        can_fuse_qkv = (
            hidden % 256 == 0
            and all((p + k) in tensors for k in ("attn_q.weight", "attn_k.weight", "attn_v.weight"))
            and all(tensors[p + k]["kind"] in qkv_kinds for k in ("attn_q.weight", "attn_k.weight", "attn_v.weight"))
        )
        if can_fuse_qkv and fold_rms_norm and (p + "attn_norm.weight") in tensors:
            qkv = tape.op(
                "fused_attn_qkv",
                [x],
                (1, q_dim + 2 * kv_dim),
                {
                    "layer": layer,
                    "hidden": hidden,
                    "q_dim": q_dim,
                    "kv_dim": kv_dim,
                    "weight_q": p + "attn_q.weight",
                    "weight_k": p + "attn_k.weight",
                    "weight_v": p + "attn_v.weight",
                    "weight_norm": p + "attn_norm.weight",
                },
                name=f"l{layer}_norm_attn_qkv",
            )
        else:
            h = tape.op(
                "rms_norm",
                [x],
                (1, hidden),
                {"layer": layer, "hidden": hidden, "weight": p + "attn_norm.weight"},
                name=f"l{layer}_attn_norm",
            )
            q = tape.op("matmul", [h], (1, q_dim), {"layer": layer, "role": "attn_q", "weight": p + "attn_q.weight"}, name=f"l{layer}_q")
            k = tape.op("matmul", [h], (1, kv_dim), {"layer": layer, "role": "attn_k", "weight": p + "attn_k.weight"}, name=f"l{layer}_k")
            v = tape.op("matmul", [h], (1, kv_dim), {"layer": layer, "role": "attn_v", "weight": p + "attn_v.weight"}, name=f"l{layer}_v")
            qkv = [q, k, v]

        kv_id = tape.declare_state(
            f"kv_f16_{layer}",
            (slots * ctx, kv_dim * 2),
            dtype="f16",
            layer=layer,
            kind="kv_f16",
        )
        attn_inputs = [qkv, kv_id] if not isinstance(qkv, list) else [*qkv, kv_id]
        attn = tape.op(
            "qwen3moe_attention",
            attn_inputs,
            (1, q_dim),
            {
                "layer": layer,
                "heads": heads,
                "kv_heads": kv_heads,
                "head_dim": head_dim,
                "rotary": rotary if is_sliding else 0,
                "window": window if is_sliding else 0,
                "context": ctx,
                "slots": slots,
                "state": kv_id,
                "weight_qn": p + "attn_q_norm.weight",
                "weight_kn": p + "attn_k_norm.weight",
            },
            name=f"l{layer}_attn",
        )
        attn_proj = tape.op(
            "matmul",
            [attn],
            (1, hidden),
            {
                "layer": layer,
                "role": "attn_out",
                "weight": p + "attn_output.weight",
            },
            name=f"l{layer}_attn_out",
        )
        post_attn_w = p + ("post_attention_norm.weight" if (p + "post_attention_norm.weight") in tensors else "attn_post_norm.weight")
        x = tape.op(
            "post_norm_residual",
            [attn_proj, x],
            (1, hidden),
            {
                "layer": layer,
                "role": "post_attn_norm",
                "hidden": hidden,
                "eps": eps,
                "src_buf": "mlp_out",
                "weight": post_attn_w,
            },
            name=f"l{layer}_post_attn_norm",
        )

        route = tape.op(
            "qwen3moe_router",
            [x],
            (1, top_k),
            {
                "layer": layer,
                "hidden": hidden,
                "experts": experts,
                "top_k": top_k,
                "norm_topk": norm_topk,
                "eps": eps,
                "weight_norm": p + "ffn_norm.weight",
                "weight_router": p + "ffn_gate_inp.weight",
                "weight_bias": p + "exp_probs_b.bias",
            },
            name=f"l{layer}_moe_route",
        )
        fgu = tape.op(
            "qwen3moe_fgu",
            [route],
            (top_k, expert_ffn),
            {
                "layer": layer,
                "hidden": hidden,
                "experts": experts,
                "expert_ffn": expert_ffn,
                "top_k": top_k,
                "weight_gate": p + "ffn_gate_exps.weight",
                "weight_up": p + "ffn_up_exps.weight",
            },
            name=f"l{layer}_moe_fgu",
        )
        routed = tape.op(
            "qwen3moe_down_residual",
            [fgu, route],
            (1, hidden),
            {
                "layer": layer,
                "hidden": hidden,
                "experts": experts,
                "expert_ffn": expert_ffn,
                "top_k": top_k,
                "out_buf": "mlp_out",
                "weight_down": p + "ffn_down_exps.weight",
            },
            name=f"l{layer}_moe_down",
        )
        mlp_sum = tape.op(
            "qwen3moe_shexp",
            [route, routed],
            (1, hidden),
            {
                "layer": layer,
                "hidden": hidden,
                "shared_ffn": shared_ffn,
                "out_buf": "mlp_out",
                "weight_gate": p + "ffn_gate_shexp.weight",
                "weight_up": p + "ffn_up_shexp.weight",
                "weight_down": p + "ffn_down_shexp.weight",
            },
            name=f"l{layer}_shexp",
        )
        post_ffw_w = p + ("post_ffw_norm.weight" if (p + "post_ffw_norm.weight") in tensors else "ffn_post_norm.weight")
        x = tape.op(
            "post_norm_residual",
            [mlp_sum, x],
            (1, hidden),
            {
                "layer": layer,
                "role": "post_ffw_norm",
                "hidden": hidden,
                "eps": eps,
                "src_buf": "mlp_out",
                "weight": post_ffw_w,
            },
            name=f"l{layer}_post_ffw_norm",
        )

    if last == num_layers:
        h_final = tape.op(
            "rms_norm",
            [x],
            (1, hidden),
            {"layer": num_layers, "hidden": hidden, "weight": "output_norm.weight"},
            name="final_norm",
        )
        head_weight = "token_embd.weight" if cfg.get("tied_embeddings") else "output.weight"
        logits = tape.op(
            "matmul",
            [h_final],
            (1, vocab),
            {"role": "lm_head", "vocab": vocab, "hidden": hidden, "weight": head_weight},
            name="logits",
        )
        tape.op(
            "sample",
            [logits],
            (1, 1),
            {"vocab": vocab, "mode": "top_k_top_p"},
            name="sampled_token",
        )

    return tape


def compile_bienenelfe_direct_stage(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    target: str = "metal",
    context: int | None = None,
    slots: int = 1,
    fold_rms_norm: bool = True,
    compile_spirv: bool = False,
) -> dict[str, Any]:
    """Compile a direct-GGUF Bienenelfe-1 slice [first, last) via ShapeTape -> StageImageV2."""
    from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir

    tape = build_bienenelfe_tape(
        manifest,
        first,
        last,
        context=context,
        slots=slots,
        fold_rms_norm=fold_rms_norm,
    )
    portable = lower_tape_to_stage_ir(
        tape,
        manifest,
        first=first,
        last=last,
        context=context,
        tile_attention=False,
        projection_tile=None,
        tensor_prefill=False,
    )
    if target == "portable":
        return portable
    return link_stage_image(
        portable,
        target=target,
        compile_spirv=compile_spirv,
    )
