"""Declarative ShapeTape inference recipe and direct-GGUF compiler for Qwen3-MoE
(e.g. Qwen3-Coder-30B-A3B-Instruct / Qwen3-30B-A3B).

Architecture (`qwen3moe`):
  - All layers use full causal grouped-query attention (e.g. 32 Q heads, 4 KV heads,
    head_dim = 128 -> query_width = 4,096 != hidden = 2,048), per-head Q/K RMSNorm,
    NEOX halves RoPE (theta = 10,000,000), and no Q output gate.
  - Every layer MLP is a sparse Mixture of Experts (e.g. 128 experts, top-8 softmax
    router renormalized to sum 1, SwiGLU expert_ffn = 768 with separate gate & up
    expert tensors, no shared expert).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ygaraty.compiler.kernel_registry import link_stage_image
from ygaraty.compiler.shapes import ShapeTape


def inspect_qwen3moe_gguf(
    path: str | Path, *, context: int = 16384
) -> dict[str, Any]:
    """Read raw Qwen3-MoE GGUF headers directly into a StageImageV2 manifest."""
    from ygaraty.backends.webgpu.checkpoints import gguf_remote

    p = Path(path).expanduser().resolve()
    expected = [p.with_name(n) for n in gguf_remote.split_names(p.name)]
    paths = expected if all(cand.is_file() for cand in expected) else [p]
    header = gguf_remote.read_split_headers(paths)

    arch = header.architecture()
    if arch not in ("qwen3moe", "qwen3_moe"):
        raise ValueError(f"Expected qwen3moe GGUF architecture, got {arch!r}")

    layers = int(header.get("block_count"))
    hidden = int(header.get("embedding_length"))
    heads = int(header.get("attention.head_count"))
    kv_heads = int(header.get("attention.head_count_kv"))
    head_dim = int(header.get("attention.key_length") or 128)
    experts = int(header.get("expert_count"))
    top_k = int(header.get("expert_used_count"))
    expert_ffn = int(header.get("expert_feed_forward_length"))
    eps = float(header.get("attention.layer_norm_rms_epsilon", 1e-6))
    rope_base = float(header.get("rope.freq_base", 10000000.0))
    rotary = int(header.get("rope.dimension_count") or head_dim)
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
            "family": "qwen3moe",
            "layers": layers,
            "hidden": hidden,
            "intermediate": top_k * 2 * expert_ffn,
            "expert_ffn": expert_ffn,
            "experts": experts,
            "top_k": top_k,
            "norm_topk": True,
            "hc": 1,
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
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


def build_qwen3moe_tape(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    context: int | None = None,
    slots: int = 1,
    fold_rms_norm: bool = True,
) -> ShapeTape:
    """Describe a Qwen3-MoE stage slice [first, last) as a ShapeTape graph."""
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
    norm_topk = bool(cfg.get("norm_topk", True))
    eps = float(cfg.get("eps", 1e-6))

    if "token_embd.weight" in tensors:
        vocab = int(tensors["token_embd.weight"]["shape"][0])
    elif "output.weight" in tensors:
        vocab = int(tensors["output.weight"]["shape"][0])
    else:
        vocab = int(cfg.get("vocab", 151936))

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
            if can_fuse_qkv:
                qkv = tape.op(
                    "fused_attn_qkv",
                    [h],
                    (1, q_dim + 2 * kv_dim),
                    {
                        "layer": layer,
                        "hidden": hidden,
                        "q_dim": q_dim,
                        "kv_dim": kv_dim,
                        "weight_q": p + "attn_q.weight",
                        "weight_k": p + "attn_k.weight",
                        "weight_v": p + "attn_v.weight",
                    },
                    name=f"l{layer}_attn_qkv",
                )
            else:
                q = tape.op(
                    "matmul", [h], (1, q_dim),
                    {"layer": layer, "role": "attn_q", "weight": p + "attn_q.weight"},
                    name=f"l{layer}_q",
                )
                k = tape.op(
                    "matmul", [h], (1, kv_dim),
                    {"layer": layer, "role": "attn_k", "weight": p + "attn_k.weight"},
                    name=f"l{layer}_k",
                )
                v = tape.op(
                    "matmul", [h], (1, kv_dim),
                    {"layer": layer, "role": "attn_v", "weight": p + "attn_v.weight"},
                    name=f"l{layer}_v",
                )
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
                "context": ctx,
                "slots": slots,
                "state": kv_id,
                "weight_qn": p + "attn_q_norm.weight",
                "weight_kn": p + "attn_k_norm.weight",
            },
            name=f"l{layer}_attn",
        )
        x = tape.op(
            "down_residual_add",
            [attn, x],
            (1, hidden),
            {
                "layer": layer,
                "role": "attn_out",
                "in_dim": q_dim,
                "out_dim": hidden,
                "weight": p + "attn_output.weight",
            },
            name=f"l{layer}_attn_out",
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
        x = tape.op(
            "qwen3moe_down_residual",
            [fgu, route, x],
            (1, hidden),
            {
                "layer": layer,
                "hidden": hidden,
                "experts": experts,
                "expert_ffn": expert_ffn,
                "top_k": top_k,
                "weight_down": p + "ffn_down_exps.weight",
            },
            name=f"l{layer}_moe_down",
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


def compile_qwen3moe_direct_stage(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    target: str = "metal",
    context: int | None = None,
    slots: int = 1,
    fold_rms_norm: bool = True,
    compile_spirv: bool = False,
    projection_tile: int | None = 256,
    tensor_prefill: bool = True,
) -> dict[str, Any]:
    """Compile a direct-GGUF Qwen3-MoE slice [first, last) via ShapeTape -> StageImageV2."""
    from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir

    tape = build_qwen3moe_tape(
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
        tile_attention=True,
        projection_tile=projection_tile if tensor_prefill else None,
        tensor_prefill=tensor_prefill,
    )
    if target == "portable":
        return portable
    return link_stage_image(
        portable,
        target=target,
        compile_spirv=compile_spirv,
    )
