"""Declarative ShapeTape inference recipes for Qwen3.5 & S5 dense/hybrid models.

Covers ``qwen3.5-0.8b``, ``qwen3.5-2b``, ``qwen3.5-4b``, ``s5-nano``,
``qwen3.5-9b``, and ``qwen3.8-27b`` using
the unified ``ygaraty.compiler.shapes.ShapeTape``, with optional operator fusion
(``fused_qkv_gate_ab``, ``fused_gate_up_swiglu``, ``down_residual_add``) to
maximize single-worker GPU utilization on Apple Metal and Linux Vulkan.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ygaraty.backends.webgpu.distribution import (
    compile_distribution as compile_qwen35_distribution,
)
from ygaraty.backends.webgpu.distribution import (
    compile_stage as compile_qwen35_stage,
)
from ygaraty.compiler.shapes import ShapeTape

# Canonical dense/hybrid Qwen3.5 family presets.
QWEN35_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.5-0.8b": {
        "family": "qwen35",
        "layers": 24,
        "hidden": 1024,
        "intermediate": 3584,
        "heads": 8,
        "kv_heads": 2,
        "head_dim": 256,
        "kh": 16,
        "vh": 16,
        "dh": 128,
        "kernel": 4,
        "tied_embeddings": True,
        "vocab": 151936,
        "context": 16384,
        "default_quant": "Q4_K_M",
        "approx_weight_bytes": 550 * 1024 * 1024,
    },
    "qwen3.5-2b": {
        "family": "qwen35",
        "layers": 24,
        "hidden": 2048,
        "intermediate": 6144,
        "heads": 8,
        "kv_heads": 2,
        "head_dim": 256,
        "kh": 16,
        "vh": 16,
        "dh": 128,
        "kernel": 4,
        "tied_embeddings": True,
        "vocab": 248320,
        "context": 16384,
        "default_quant": "Q4_K_M",
        "approx_weight_bytes": 1280 * 1024 * 1024,
    },
    "qwen3.5-4b": {
        "family": "qwen35",
        "layers": 32,
        "hidden": 2560,
        "intermediate": 9216,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "kh": 16,
        "vh": 32,
        "dh": 128,
        "kernel": 4,
        "tied_embeddings": True,
        "vocab": 248320,
        "context": 16384,
        "default_quant": "Q4_K_M",
        "approx_weight_bytes": 2740 * 1024 * 1024,
    },
    "s5-nano": {
        "family": "qwen35",
        "layers": 32,
        "hidden": 2560,
        "intermediate": 9216,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "kh": 16,
        "vh": 32,
        "dh": 128,
        "kernel": 4,
        "tied_embeddings": True,
        "vocab": 151936,
        "context": 16384,
        "default_quant": "Q4_K_M",
        "approx_weight_bytes": 2650 * 1024 * 1024,
    },
    "qwen3.5-9b": {
        "family": "qwen35",
        "layers": 32,
        "hidden": 4096,
        "intermediate": 12288,
        "heads": 16,
        "kv_heads": 4,
        "head_dim": 256,
        "kh": 16,
        "vh": 32,
        "dh": 128,
        "kernel": 4,
        "tied_embeddings": False,
        "vocab": 151936,
        "context": 16384,
        "default_quant": "Q4_K_M",
        "approx_weight_bytes": 5450 * 1024 * 1024,
    },
    "qwen3.8-27b": {
        "family": "qwen35",
        "layers": 64,
        "hidden": 5120,
        "intermediate": 17408,
        "heads": 24,
        "kv_heads": 4,
        "head_dim": 256,
        "kh": 16,
        "vh": 48,
        "dh": 128,
        "kernel": 4,
        "tied_embeddings": False,
        "vocab": 151936,
        "context": 16384,
        "default_quant": "Q4_K_M",
        "approx_weight_bytes": 17200 * 1024 * 1024,
    },
}


def preset_manifest(name: str, *, context: int | None = None) -> dict[str, Any]:
    """Build a synthetic GGUF-compatible manifest for a named Qwen3.5/S5 preset."""
    if name not in QWEN35_PRESETS:
        raise KeyError(f"Unknown Qwen3.5 preset: {name!r}")
    p = QWEN35_PRESETS[name]
    layers = p["layers"]
    hidden = p["hidden"]
    inter = p["intermediate"]
    vocab = p["vocab"]
    ctx = int(context if context is not None else p["context"])
    recurrent = [(i % 4) != 3 for i in range(layers)]

    # Approximate Q4_K (4.5 bits/weight) and Q6_K (6.56 bits/weight) tensor sizes.
    def q4k(rows: int, cols: int) -> int:
        return rows * ((cols + 255) // 256) * 144

    def q6k(rows: int, cols: int) -> int:
        return rows * ((cols + 255) // 256) * 210

    off = 4096
    tensors: dict[str, dict[str, Any]] = {}

    def add(tname: str, shape: list[int], nbytes: int, kind: str) -> None:
        nonlocal off
        tensors[tname] = {
            "shard": 0,
            "offset": off,
            "nbytes": nbytes,
            "shape": shape,
            "kind": kind,
        }
        off += nbytes

    add("token_embd.weight", [vocab, hidden], q6k(vocab, hidden), "Q6_K")
    add("output_norm.weight", [hidden], hidden * 4, "F32")
    if not p["tied_embeddings"]:
        add("output.weight", [vocab, hidden], q6k(vocab, hidden), "Q6_K")

    conv_dim = (2 * p["kh"] + p["vh"]) * p["dh"]
    val_dim = p["vh"] * p["dh"]
    attn_dim = p["heads"] * p["head_dim"]
    kv_dim = p["kv_heads"] * p["head_dim"]

    for i in range(layers):
        pfx = f"blk.{i}."
        add(pfx + "attn_norm.weight", [hidden], hidden * 4, "F32")
        add(pfx + "post_attention_norm.weight", [hidden], hidden * 4, "F32")
        if recurrent[i]:
            add(pfx + "attn_qkv.weight", [conv_dim, hidden], q4k(conv_dim, hidden), "Q4_K")
            add(pfx + "attn_gate.weight", [val_dim, hidden], q4k(val_dim, hidden), "Q4_K")
            add(pfx + "ssm_alpha.weight", [p["vh"], hidden], q4k(p["vh"], hidden), "Q4_K")
            add(pfx + "ssm_beta.weight", [p["vh"], hidden], q4k(p["vh"], hidden), "Q4_K")
            add(pfx + "ssm_conv1d.weight", [conv_dim, p["kernel"]], conv_dim * p["kernel"] * 4, "F32")
            for name in ("ssm_a", "ssm_dt.bias"):
                add(pfx + name, [p["vh"]], p["vh"] * 4, "F32")
            add(pfx + "ssm_norm.weight", [p["dh"]], p["dh"] * 4, "F32")
            add(pfx + "ssm_out.weight", [hidden, val_dim], q4k(hidden, val_dim), "Q4_K")
        else:
            add(pfx + "attn_q.weight", [attn_dim * 2, hidden], q4k(attn_dim * 2, hidden), "Q4_K")
            add(pfx + "attn_k.weight", [kv_dim, hidden], q4k(kv_dim, hidden), "Q4_K")
            add(pfx + "attn_v.weight", [kv_dim, hidden], q4k(kv_dim, hidden), "Q4_K")
            add(pfx + "attn_q_norm.weight", [p["head_dim"]], p["head_dim"] * 4, "F32")
            add(pfx + "attn_k_norm.weight", [p["head_dim"]], p["head_dim"] * 4, "F32")
            add(pfx + "attn_output.weight", [hidden, attn_dim], q4k(hidden, attn_dim), "Q4_K")
        add(pfx + "ffn_gate.weight", [inter, hidden], q4k(inter, hidden), "Q4_K")
        add(pfx + "ffn_up.weight", [inter, hidden], q4k(inter, hidden), "Q4_K")
        add(pfx + "ffn_down.weight", [hidden, inter], q6k(hidden, inter), "Q6_K")

    return {
        "paths": [f"{name}-{p['default_quant']}.gguf"],
        "config": {
            "family": "qwen35",
            "model": name,
            "layers": layers,
            "hidden": hidden,
            "intermediate": inter,
            "hc": 1,
            "heads": p["heads"],
            "kv_heads": p["kv_heads"],
            "head_dim": p["head_dim"],
            "kh": p["kh"],
            "vh": p["vh"],
            "dh": p["dh"],
            "kernel": p["kernel"],
            "top_k": 1,
            "experts": 1,
            "tied_embeddings": p["tied_embeddings"],
            "context": ctx,
            "recurrent": recurrent,
        },
        "tensors": tensors,
    }


def build_qwen35_tape(
    manifest: Mapping[str, Any],
    first: int,
    last: int,
    *,
    context: int | None = None,
    slots: int = 1,
    fuse_projections: bool = True,
    fold_rms_norm: bool = False,
) -> ShapeTape:
    """Describe a Qwen3.5 / S5 stage slice [first, last) as a unified ShapeTape.

    When ``fuse_projections=True`` (default), emits fused decode ops:
    - ``fused_qkv_gate_ab`` (1 dispatch instead of 4 per DeltaNet layer)
    - ``fused_gate_up_swiglu`` (1 dispatch instead of 3 per dense MLP)
    - ``down_residual_add`` (fused down-projection + residual add)
    """
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    num_layers = int(cfg["layers"])
    if not 0 <= first < last <= num_layers:
        raise ValueError(
            f"Invalid layer range [{first}, {last}) for {num_layers} layers"
        )
    ctx = int(context if context is not None else cfg.get("context", 16384))
    hidden = int(cfg["hidden"])
    inter = int(cfg["intermediate"])
    heads = int(cfg.get("heads", cfg.get("attention_heads", 16)))
    kv_heads = int(cfg.get("kv_heads", cfg.get("attention_kv_heads", 4)))
    head_dim = int(cfg.get("head_dim", 256))
    kh = int(cfg.get("kh", cfg.get("linear_k_heads", 16)))
    vh = int(cfg.get("vh", cfg.get("linear_v_heads", 32)))
    dh = int(cfg.get("dh", 128))
    kernel = int(cfg.get("kernel", 4))
    tied = bool(cfg.get("tied_embeddings", False))
    recurrent = list(cfg.get("recurrent") or [(i % 4) != 3 for i in range(num_layers)])
    if "token_embd.weight" in tensors:
        vocab = int(tensors["token_embd.weight"]["shape"][0])
    elif "output.weight" in tensors:
        vocab = int(tensors["output.weight"]["shape"][0])
    else:
        vocab = int(cfg.get("vocab", 0))

    conv_dim = (2 * kh + vh) * dh
    val_dim = vh * dh
    attn_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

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

    can_fold_norm = bool(
        fold_rms_norm and fuse_projections and hidden <= 5120 and hidden % 256 == 0
    )
    supported_fused_quants = {"Q4_K", "Q5_K", "Q6_K", "Q8_0"}

    for layer in range(first, last):
        pfx = f"blk.{layer}."
        if recurrent[layer]:
            conv_state = tape.declare_state(
                f"conv_state_{layer}",
                (slots * max(1, kernel - 1), conv_dim),
                dtype="f32",
                layer=layer,
                kind="conv1d",
            )
            delta_state = tape.declare_state(
                f"delta_state_{layer}",
                (slots * vh, dh * dh),
                dtype="f32",
                layer=layer,
                kind="deltanet",
            )
            delta_kinds = tuple(
                manifest["tensors"][pfx + name + ".weight"]["kind"]
                for name in ("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta")
            )
            if can_fold_norm and set(delta_kinds) <= supported_fused_quants:
                fuse_delta = True
                fold_this_attn = True
            else:
                fuse_delta = fuse_projections and delta_kinds in (
                    ("Q4_K",) * 4,
                    ("Q5_K", "Q4_K", "Q8_0", "Q8_0"),
                    ("Q6_K", "Q4_K", "Q4_K", "Q4_K"),
                )
                fold_this_attn = False
            if fold_this_attn:
                qkv_z_ab = tape.op(
                    "fused_qkv_gate_ab",
                    [x],
                    (1, conv_dim + val_dim + 2 * vh),
                    {
                        "layer": layer,
                        "hidden": hidden,
                        "conv_dim": conv_dim,
                        "val_dim": val_dim,
                        "vh": vh,
                        "weight_norm": pfx + "attn_norm.weight",
                        "weight_qkv": pfx + "attn_qkv.weight",
                        "weight_gate": pfx + "attn_gate.weight",
                        "weight_alpha": pfx + "ssm_alpha.weight",
                        "weight_beta": pfx + "ssm_beta.weight",
                    },
                    name=f"l{layer}_qkv_z_ab",
                )
            else:
                h = tape.op(
                    "rms_norm",
                    [x],
                    (1, hidden),
                    {"layer": layer, "hidden": hidden, "weight": pfx + "attn_norm.weight"},
                    name=f"l{layer}_attn_norm",
                )
                if fuse_delta:
                    qkv_z_ab = tape.op(
                        "fused_qkv_gate_ab",
                        [h],
                        (1, conv_dim + val_dim + 2 * vh),
                        {
                            "layer": layer,
                            "hidden": hidden,
                            "conv_dim": conv_dim,
                            "val_dim": val_dim,
                            "vh": vh,
                            "weight_qkv": pfx + "attn_qkv.weight",
                            "weight_gate": pfx + "attn_gate.weight",
                            "weight_alpha": pfx + "ssm_alpha.weight",
                            "weight_beta": pfx + "ssm_beta.weight",
                        },
                        name=f"l{layer}_qkv_z_ab",
                    )
                else:
                    qkv = tape.op(
                        "matmul",
                        [h],
                        (1, conv_dim),
                        {"layer": layer, "role": "qkv", "weight": pfx + "attn_qkv.weight"},
                        name=f"l{layer}_qkv",
                    )
                    z = tape.op(
                        "matmul",
                        [h],
                        (1, val_dim),
                        {"layer": layer, "role": "gate", "weight": pfx + "attn_gate.weight"},
                        name=f"l{layer}_z",
                    )
                    alpha = tape.op(
                        "matmul",
                        [h],
                        (1, vh),
                        {"layer": layer, "role": "alpha", "weight": pfx + "ssm_alpha.weight"},
                        name=f"l{layer}_alpha",
                    )
                    beta = tape.op(
                        "matmul",
                        [h],
                        (1, vh),
                        {"layer": layer, "role": "beta", "weight": pfx + "ssm_beta.weight"},
                        name=f"l{layer}_beta",
                    )
                    qkv_z_ab = tape.op(
                        "causal_conv1d",
                        [qkv, z, alpha, beta, conv_state],
                        (1, conv_dim),
                        {
                            "layer": layer,
                            "conv_dim": conv_dim,
                            "kernel": kernel,
                            "state": conv_state,
                            "weight": pfx + "ssm_conv1d.weight",
                        },
                        name=f"l{layer}_conv",
                    )

            if fuse_delta:
                qkv_conv = tape.op(
                    "causal_conv1d",
                    [qkv_z_ab, conv_state],
                    (1, conv_dim),
                    {
                        "layer": layer,
                        "conv_dim": conv_dim,
                        "kernel": kernel,
                        "state": conv_state,
                        "weight": pfx + "ssm_conv1d.weight",
                    },
                    name=f"l{layer}_conv",
                )
            else:
                qkv_conv = qkv_z_ab

            delta_out = tape.op(
                "gated_delta",
                [qkv_conv, delta_state],
                (1, val_dim),
                {
                    "layer": layer,
                    "vh": vh,
                    "dh": dh,
                    "slots": slots,
                    "state": delta_state,
                },
                name=f"l{layer}_delta",
            )
            x = tape.op(
                "down_residual_add",
                [delta_out, x],
                (1, hidden),
                {
                    "layer": layer,
                    "role": "ssm_out",
                    "in_dim": val_dim,
                    "out_dim": hidden,
                    "weight": pfx + "ssm_out.weight",
                },
                name=f"l{layer}_attn_res",
            )
        else:
            kv_state = tape.declare_state(
                f"kv_f16_{layer}",
                (slots * ctx, kv_dim * 2),
                dtype="f16",
                layer=layer,
                kind="kv_f16",
            )
            attn_kinds = tuple(
                manifest["tensors"][pfx + name + ".weight"]["kind"]
                for name in ("attn_q", "attn_k", "attn_v")
            )
            fuse_full_qkv = (
                fuse_projections
                and hidden <= 5120
                and hidden % 256 == 0
                and set(attn_kinds) <= supported_fused_quants
            )
            if fuse_full_qkv:
                qkv_attrs: dict[str, Any] = {
                    "layer": layer,
                    "hidden": hidden,
                    "q_dim": attn_dim * 2,
                    "kv_dim": kv_dim,
                    "weight_q": pfx + "attn_q.weight",
                    "weight_k": pfx + "attn_k.weight",
                    "weight_v": pfx + "attn_v.weight",
                }
                if can_fold_norm:
                    qkv_attrs["weight_norm"] = pfx + "attn_norm.weight"
                    qkv_in = x
                else:
                    qkv_in = tape.op(
                        "rms_norm",
                        [x],
                        (1, hidden),
                        {"layer": layer, "hidden": hidden, "weight": pfx + "attn_norm.weight"},
                        name=f"l{layer}_attn_norm",
                    )
                full_qkv = tape.op(
                    "fused_attn_qkv",
                    [qkv_in],
                    (1, attn_dim * 2 + 2 * kv_dim),
                    qkv_attrs,
                    name=f"l{layer}_attn_qkv",
                )
                att_inputs = [full_qkv, kv_state]
            else:
                h = tape.op(
                    "rms_norm",
                    [x],
                    (1, hidden),
                    {"layer": layer, "hidden": hidden, "weight": pfx + "attn_norm.weight"},
                    name=f"l{layer}_attn_norm",
                )
                q = tape.op(
                    "matmul",
                    [h],
                    (1, attn_dim * 2),
                    {"layer": layer, "role": "attn_q", "weight": pfx + "attn_q.weight"},
                    name=f"l{layer}_q",
                )
                k = tape.op(
                    "matmul",
                    [h],
                    (1, kv_dim),
                    {"layer": layer, "role": "attn_k", "weight": pfx + "attn_k.weight"},
                    name=f"l{layer}_k",
                )
                v = tape.op(
                    "matmul",
                    [h],
                    (1, kv_dim),
                    {"layer": layer, "role": "attn_v", "weight": pfx + "attn_v.weight"},
                    name=f"l{layer}_v",
                )
                att_inputs = [q, k, v, kv_state]
            att = tape.op(
                "grouped_attention",
                att_inputs,
                (1, attn_dim),
                {
                    "layer": layer,
                    "heads": heads,
                    "kv_heads": kv_heads,
                    "head_dim": head_dim,
                    "context": ctx,
                    "slots": slots,
                    "state": kv_state,
                },
                name=f"l{layer}_att",
            )
            x = tape.op(
                "down_residual_add",
                [att, x],
                (1, hidden),
                {
                    "layer": layer,
                    "role": "attn_out",
                    "in_dim": attn_dim,
                    "out_dim": hidden,
                    "weight": pfx + "attn_output.weight",
                },
                name=f"l{layer}_attn_res",
            )

        # Dense SwiGLU MLP
        fuse_mlp = fuse_projections and all(
            manifest["tensors"][pfx + name + ".weight"]["kind"] == "Q4_K"
            for name in ("ffn_gate", "ffn_up")
        )
        if fuse_mlp and can_fold_norm:
            mlp_act = tape.op(
                "fused_gate_up_swiglu",
                [x],
                (1, inter),
                {
                    "layer": layer,
                    "hidden": hidden,
                    "intermediate": inter,
                    "weight_norm": pfx + "post_attention_norm.weight",
                    "weight_gate": pfx + "ffn_gate.weight",
                    "weight_up": pfx + "ffn_up.weight",
                },
                name=f"l{layer}_swiglu",
            )
        else:
            mh = tape.op(
                "rms_norm",
                [x],
                (1, hidden),
                {
                    "layer": layer,
                    "hidden": hidden,
                    "weight": pfx + "post_attention_norm.weight",
                },
                name=f"l{layer}_mlp_norm",
            )
            if fuse_mlp:
                mlp_act = tape.op(
                    "fused_gate_up_swiglu",
                    [mh],
                    (1, inter),
                    {
                        "layer": layer,
                        "hidden": hidden,
                        "intermediate": inter,
                        "weight_gate": pfx + "ffn_gate.weight",
                        "weight_up": pfx + "ffn_up.weight",
                    },
                    name=f"l{layer}_swiglu",
                )
            else:
                g = tape.op(
                    "matmul",
                    [mh],
                    (1, inter),
                    {"layer": layer, "role": "ffn_gate", "weight": pfx + "ffn_gate.weight"},
                    name=f"l{layer}_gate",
                )
                u = tape.op(
                    "matmul",
                    [mh],
                    (1, inter),
                    {"layer": layer, "role": "ffn_up", "weight": pfx + "ffn_up.weight"},
                    name=f"l{layer}_up",
                )
                mlp_act = tape.op(
                    "silu_mul",
                    [g, u],
                    (1, inter),
                    {"layer": layer, "intermediate": inter},
                    name=f"l{layer}_swiglu",
                )

        x = tape.op(
            "down_residual_add",
            [mlp_act, x],
            (1, hidden),
            {
                "layer": layer,
                "role": "ffn_down",
                "in_dim": inter,
                "out_dim": hidden,
                "weight": pfx + "ffn_down.weight",
            },
            name=f"l{layer}_mlp_res",
        )

    if last == num_layers and vocab > 0:
        x_norm = tape.op(
            "rms_norm",
            [x],
            (1, hidden),
            {"layer": num_layers, "hidden": hidden, "weight": "output_norm.weight"},
            name="final_norm",
        )
        head_weight = "token_embd.weight" if tied else "output.weight"
        logits = tape.op(
            "matmul",
            [x_norm],
            (1, vocab),
            {
                "role": "lm_head",
                "vocab": vocab,
                "hidden": hidden,
                "weight": head_weight,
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

    return tape


__all__ = [
    "QWEN35_PRESETS",
    "build_qwen35_tape",
    "compile_qwen35_distribution",
    "compile_qwen35_stage",
    "preset_manifest",
]
