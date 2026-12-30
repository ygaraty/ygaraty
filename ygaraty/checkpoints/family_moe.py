"""MoE checkpoint family validators (Kolibri-1, Qwen3-MoE, Qwen3-Next)."""

from .family_base import PACKED, Family, finding
from .family_dense import _rope_theta

FAST = {
    "Q4_K",
    "Q5_K",
    "Q6_K",
}  # what the expert kernel decodes (the matrix-vector kernel's word-wise decoders)
KOLIBRI_LAYER_TYPES = {"sliding_attention", "full_attention"}


class Kolibri(Family):
    """Kolibri-1 (`kolibri1`): see `kolibri_gguf` for the layer and the GGUF layout our converter writes."""

    def geometry(self, config, header):
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        head_dim = config.get("head_dim") or hidden // heads
        kv, experts, top_k = (
            config["num_key_value_heads"],
            config["num_experts"],
            config["num_experts_per_tok"],
        )
        expert_ffn, shared_ffn = (
            config["moe_intermediate_size"],
            config["shared_expert_intermediate_size"],
        )
        t = header.tensors if header is not None else {}
        vocab = (
            t["token_embd.weight"].shape[0]
            if "token_embd.weight" in t
            else config["vocab_size"]
        )
        return dict(
            layers=config["num_hidden_layers"],
            hidden=hidden,
            heads=heads,
            kv_heads=kv,
            head_dim=head_dim,
            vocab=vocab,
            experts=experts,
            top_k=top_k,
            expert_ffn=expert_ffn,
            shared_ffn=shared_ffn,
            window=config.get("sliding_window"),
            rope_theta=_rope_theta(config),
            eps=config.get("rms_norm_eps", 1e-6),
            attention_scale=head_dim**-0.5,
            sliding=[
                kind == "sliding_attention"
                for kind in config.get("layer_types") or []
            ],
            context=config.get("max_position_embeddings"),
            tied_embeddings=False,
            # per-token MLP scratch: the routed experts' gate/up rows (stage_memory's `intermediate`), and
            # their outputs, the router logits, the shared expert and the normalized Q/K
            intermediate=top_k * 2 * expert_ffn,
            scratch_width=top_k * hidden
            + experts
            + 2 * shared_ffn
            + heads * head_dim
            + 3 * kv * head_dim,
        )

    def check(self, config, header):
        out = []
        arch = header.architecture()
        if arch not in ("kolibri1", "bienenelfe1") or config.get("model_type") not in ("kolibri1", "bienenelfe1"):
            out.append(
                finding(
                    "error",
                    f"GGUF architecture {arch!r} / config model_type {config.get('model_type')!r}: "
                    "need kolibri1 or bienenelfe1",
                )
            )
            return out
        g = self.geometry(config, header)
        if g["head_dim"] not in (64, 128):
            out.append(
                finding(
                    "error",
                    f"head_dim {g['head_dim']}: the stage supports 64 or 128",
                )
            )
        if g["heads"] % g["kv_heads"] or g["heads"] // g["kv_heads"] > 16:
            out.append(
                finding(
                    "error",
                    f"{g['heads']} query heads over {g['kv_heads']} KV heads: need a whole group of at most 16",
                )
            )
        if g["hidden"] % 256:
            out.append(
                finding(
                    "error",
                    f"hidden {g['hidden']} is not a multiple of 256 (K-quant blocks)",
                )
            )
        ffn_align = 32 if arch == "bienenelfe1" else 256
        for key in ("expert_ffn", "shared_ffn"):
            if g[key] % ffn_align:
                out.append(
                    finding(
                        "error",
                        f"{key} {g[key]} is not a multiple of {ffn_align}",
                    )
                )
        if (g["heads"] * g["head_dim"]) % 256:
            out.append(
                finding(
                    "error",
                    "attention width (heads x head_dim) is not a multiple of 256",
                )
            )
        if not 1 <= g["top_k"] <= 16 or g["experts"] < g["top_k"]:
            out.append(
                finding(
                    "error",
                    f"top {g['top_k']} of {g['experts']} experts: the router supports 1-16 of at least as many",
                )
            )
        if config.get("norm_topk_prob"):
            out.append(
                finding(
                    "error",
                    "norm_topk_prob: renormalized routing weights are not supported",
                )
            )
        if config.get("attention_bias") or config.get("mlp_bias"):
            out.append(
                finding("error", "attention/MLP biases are not supported")
            )
        if config.get("hidden_act", "silu") != "silu":
            out.append(
                finding(
                    "error",
                    f"activation {config.get('hidden_act')}: only SiLU (SwiGLU) is supported",
                )
            )
        if config.get("tie_word_embeddings"):
            out.append(finding("error", "tied embeddings are not supported"))
        rope = (
            config.get("rope_parameters") or config.get("rope_scaling") or {}
        )
        if (
            rope.get("rope_type") or rope.get("type") or "default"
        ) != "default" or rope.get("partial_rotary_factor", 1.0) != 1.0:
            out.append(
                finding(
                    "error",
                    f"RoPE {rope}: only default RoPE over the whole head is supported",
                )
            )
        types = config.get("layer_types") or []
        if len(types) != g["layers"] or set(types) - KOLIBRI_LAYER_TYPES:
            out.append(
                finding(
                    "error",
                    f"layer_types must give each of the {g['layers']} layers one of {sorted(KOLIBRI_LAYER_TYPES)}",
                )
            )
        if "sliding_attention" in types and not (
            config.get("use_sliding_window", True)
            and isinstance(g["window"], int)
            and g["window"] > 0
        ):
            out.append(
                finding(
                    "error",
                    "sliding layers need a positive integer sliding_window",
                )
            )
        if (
            header.get("block_count") is not None
            and int(header.get("block_count")) != g["layers"]
        ):
            out.append(
                finding(
                    "error",
                    "GGUF block count differs from config num_hidden_layers",
                )
            )
        pattern = header.get("attention.sliding_window_pattern")
        if pattern is not None and [bool(v) for v in pattern] != g["sliding"]:
            out.append(
                finding(
                    "error",
                    "the GGUF's sliding-window layers differ from config layer_types",
                )
            )
        out += _kolibri_tensor_findings(header, g)
        if g["context"] and g["context"] > 32768:
            out.append(
                finding(
                    "note",
                    f"context {g['context']}: serving capacity is set per bundle (prompt + generated), "
                    "and KV memory grows with it (every layer keeps its keys and values)",
                )
            )
        return out


def _kolibri_tensor_findings(header, g):
    out, t = [], header.tensors
    H, D, E = g["hidden"], g["head_dim"], g["experts"]
    q, kv, F, S = (
        g["heads"] * D,
        g["kv_heads"] * D,
        g["expert_ffn"],
        g["shared_ffn"],
    )

    def need(name, shape, allowed=PACKED):
        if name not in t:
            out.append(finding("error", f"missing tensor {name}"))
            return
        if t[name].shape != shape:
            out.append(
                finding(
                    "error", f"{name}: shape {t[name].shape}, expected {shape}"
                )
            )
        if t[name].kind not in allowed:
            out.append(
                finding(
                    "error",
                    f"{name}: type {t[name].kind} is not one of {sorted(allowed)}",
                )
            )

    vocab = g["vocab"]
    need("token_embd.weight", (vocab, H))
    need("output.weight", (vocab, H))
    need("output_norm.weight", (H,), {"F32"})
    is_bienenelfe = header.architecture() == "bienenelfe1" or "blk.0.ffn_gate_exps.weight" in t
    down_allowed = (FAST | {"Q5_0", "Q8_0"}) if is_bienenelfe else FAST
    shexp_down_allowed = (PACKED | {"Q5_0", "Q8_0"}) if is_bienenelfe else PACKED
    norm_names = (
        ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")
        if is_bienenelfe
        else ("attn_norm", "attn_post_norm", "ffn_norm", "ffn_post_norm")
    )
    layer = {
        "attn_q.weight": ((q, H), PACKED),
        "attn_k.weight": ((kv, H), PACKED),
        "attn_v.weight": ((kv, H), PACKED),
        "attn_output.weight": ((H, q), PACKED),
        "ffn_gate_shexp.weight": ((S, H), PACKED),
        "ffn_up_shexp.weight": ((S, H), PACKED),
        "ffn_down_shexp.weight": ((H, S), shexp_down_allowed),
        "ffn_down_exps.weight": ((E, H, F), down_allowed),
        "ffn_gate_inp.weight": ((E, H), {"F32"}),
        "exp_probs_b.bias": ((E,), {"F32"}),
        "attn_q_norm.weight": ((D,), {"F32"}),
        "attn_k_norm.weight": ((D,), {"F32"}),
        **{f"{n}.weight": ((H,), {"F32"}) for n in norm_names},
    }
    if is_bienenelfe:
        layer["ffn_gate_exps.weight"] = ((E, F, H), FAST)
        layer["ffn_up_exps.weight"] = ((E, F, H), FAST)
    else:
        layer["ffn_gate_up_exps.weight"] = ((E, 2 * F, H), FAST)
    for i in range(g["layers"]):
        for name, (shape, allowed) in layer.items():
            need(f"blk.{i}.{name}", shape, allowed)
    extra = sorted(
        {n.split(".", 2)[-1] for n in t if n.startswith("blk.")} - set(layer)
    )
    if extra:
        out.append(
            finding("error", f"layer tensors the stage would ignore: {extra}")
        )
    return out


QWEN3MOE_ARCHITECTURES = {"qwen3moe": "qwen3_moe"}


class Qwen3Moe(Family):
    """Qwen3-MoE (`qwen3moe`): see `qwen3moe_gguf` for the layer and llama.cpp's GGUF layout."""

    def geometry(self, config, header):
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        head_dim = config.get("head_dim") or hidden // heads
        kv, experts, top_k = (
            config["num_key_value_heads"],
            config["num_experts"],
            config["num_experts_per_tok"],
        )
        expert_ffn = config["moe_intermediate_size"]
        t = header.tensors if header is not None else {}
        vocab = (
            t["token_embd.weight"].shape[0]
            if "token_embd.weight" in t
            else config["vocab_size"]
        )
        return dict(
            layers=config["num_hidden_layers"],
            hidden=hidden,
            heads=heads,
            kv_heads=kv,
            head_dim=head_dim,
            vocab=vocab,
            experts=experts,
            top_k=top_k,
            expert_ffn=expert_ffn,
            norm_topk=bool(config.get("norm_topk_prob", False)),
            rope_theta=_rope_theta(config),
            eps=config.get("rms_norm_eps", 1e-6),
            attention_scale=head_dim**-0.5,
            context=config.get("max_position_embeddings"),
            tied_embeddings=False,
            # per-token MLP scratch: the routed experts' gate and up rows, their outputs, the router logits
            # and the normalized Q/K
            intermediate=top_k * 2 * expert_ffn,
            scratch_width=top_k * hidden
            + experts
            + heads * head_dim
            + 3 * kv * head_dim,
        )

    def check(self, config, header):
        out = []
        arch = header.architecture()
        if (
            arch not in QWEN3MOE_ARCHITECTURES
            or config.get("model_type") != QWEN3MOE_ARCHITECTURES[arch]
        ):
            out.append(
                finding(
                    "error",
                    f"GGUF architecture {arch!r} / config model_type {config.get('model_type')!r}: "
                    "need qwen3moe / qwen3_moe",
                )
            )
            return out
        g = self.geometry(config, header)
        if g["head_dim"] not in (64, 128):
            out.append(
                finding(
                    "error",
                    f"head_dim {g['head_dim']}: the stage supports 64 or 128",
                )
            )
        if g["heads"] % g["kv_heads"] or g["heads"] // g["kv_heads"] > 16:
            out.append(
                finding(
                    "error",
                    f"{g['heads']} query heads over {g['kv_heads']} KV heads: need a whole group of at most 16",
                )
            )
        for key in ("hidden", "expert_ffn"):
            if g[key] % 256:
                out.append(
                    finding(
                        "error",
                        f"{key} {g[key]} is not a multiple of 256 (K-quant blocks)",
                    )
                )
        if (g["heads"] * g["head_dim"]) % 256:
            out.append(
                finding(
                    "error",
                    "attention width (heads x head_dim) is not a multiple of 256",
                )
            )
        if not 1 <= g["top_k"] <= 16 or g["experts"] < g["top_k"]:
            out.append(
                finding(
                    "error",
                    f"top {g['top_k']} of {g['experts']} experts: the router supports 1-16 of at least as many",
                )
            )
        if config.get("decoder_sparse_step", 1) != 1 or config.get(
            "mlp_only_layers"
        ):
            out.append(
                finding(
                    "error",
                    "dense MLP layers (decoder_sparse_step > 1 or mlp_only_layers) are not supported",
                )
            )
        if config.get("shared_expert_intermediate_size"):
            out.append(
                finding(
                    "error",
                    "a shared expert is not part of qwen3moe (that is qwen2moe)",
                )
            )
        if config.get("attention_bias") or config.get("mlp_bias"):
            out.append(
                finding("error", "attention/MLP biases are not supported")
            )
        if config.get("hidden_act", "silu") != "silu":
            out.append(
                finding(
                    "error",
                    f"activation {config.get('hidden_act')}: only SiLU (SwiGLU) is supported",
                )
            )
        if config.get("tie_word_embeddings"):
            out.append(finding("error", "tied embeddings are not supported"))
        if config.get("use_sliding_window"):
            out.append(
                finding(
                    "error",
                    "sliding-window attention is not supported for qwen3moe",
                )
            )
        rope = (
            config.get("rope_parameters") or config.get("rope_scaling") or {}
        )
        if (
            rope.get("rope_type") or rope.get("type") or "default"
        ) != "default" or rope.get("partial_rotary_factor", 1.0) != 1.0:
            out.append(
                finding(
                    "error",
                    f"RoPE {rope}: only default RoPE over the whole head is supported",
                )
            )
        if (
            header.get("block_count") is not None
            and int(header.get("block_count")) != g["layers"]
        ):
            out.append(
                finding(
                    "error",
                    "GGUF block count differs from config num_hidden_layers",
                )
            )
        for key, want in (
            ("expert_count", g["experts"]),
            ("expert_used_count", g["top_k"]),
            ("expert_feed_forward_length", g["expert_ffn"]),
        ):
            if header.get(key) is not None and int(header.get(key)) != want:
                out.append(
                    finding(
                        "error",
                        f"GGUF {key} {header.get(key)} differs from the config's {want}",
                    )
                )
        out += _qwen3moe_tensor_findings(header, g)
        if g["context"] and g["context"] > 32768:
            out.append(
                finding(
                    "note",
                    f"context {g['context']}: serving capacity is set per bundle (prompt + generated), "
                    "and KV memory grows with it (every layer keeps its keys and values)",
                )
            )
        return out


def _qwen3moe_tensor_findings(header, g):
    out, t = [], header.tensors
    H, D, E = g["hidden"], g["head_dim"], g["experts"]
    q, kv, F = g["heads"] * D, g["kv_heads"] * D, g["expert_ffn"]

    def need(name, shape, allowed=PACKED):
        if name not in t:
            out.append(finding("error", f"missing tensor {name}"))
            return
        if t[name].shape != shape:
            out.append(
                finding(
                    "error", f"{name}: shape {t[name].shape}, expected {shape}"
                )
            )
        if t[name].kind not in allowed:
            out.append(
                finding(
                    "error",
                    f"{name}: type {t[name].kind} is not one of {sorted(allowed)}",
                )
            )

    need("token_embd.weight", (g["vocab"], H))
    need("output.weight", (g["vocab"], H))
    need("output_norm.weight", (H,), {"F32"})
    layer = {
        "attn_q.weight": ((q, H), PACKED),
        "attn_k.weight": ((kv, H), PACKED),
        "attn_v.weight": ((kv, H), PACKED),
        "attn_output.weight": ((H, q), PACKED),
        "ffn_gate_exps.weight": ((E, F, H), FAST),
        "ffn_up_exps.weight": ((E, F, H), FAST),
        "ffn_down_exps.weight": ((E, H, F), FAST),
        "ffn_gate_inp.weight": ((E, H), {"F32"}),
        "attn_q_norm.weight": ((D,), {"F32"}),
        "attn_k_norm.weight": ((D,), {"F32"}),
        "attn_norm.weight": ((H,), {"F32"}),
        "ffn_norm.weight": ((H,), {"F32"}),
    }
    for i in range(g["layers"]):
        for name, (shape, allowed) in layer.items():
            need(f"blk.{i}.{name}", shape, allowed)
    extra = sorted(
        {n.split(".", 2)[-1] for n in t if n.startswith("blk.")} - set(layer)
    )
    if extra:
        out.append(
            finding("error", f"layer tensors the stage would ignore: {extra}")
        )
    return out


QWEN3NEXT_STAGE = None  # no WebGPU stage runs qwen3next yet: admission reports it as an error


class Qwen3Next(Family):
    """Qwen3-Next (`qwen3next` GGUF, `qwen3_next` config), as in Qwen/Qwen3-Coder-Next-GGUF (Q4_K_M, 4 shards).

    That GGUF has llama.cpp's *legacy* DeltaNet layout, which differs from our `qwen35` GGUFs (and from newer
    llama.cpp converters, which write split `attn_qkv` / `attn_gate`):

    - `ssm_in` [2*Kh*Dk + 2*Vh*Dv, hidden] is transformers' `in_proj_qkvz` unchanged: rows grouped by key head,
      each group [q (Dk), k (Dk), v (Vh/Kh*Dv), z (Vh/Kh*Dv)]; `ssm_ba` [2*Vh, hidden] likewise [b, a] per key head.
    - Value heads stay in grouped order (value head j reads key head j div Vh/Kh), also in `ssm_conv1d`'s V
      channels (its channels are [q all heads, k all heads, v]), `ssm_a`, `ssm_dt.bias` and `ssm_out`'s columns.
      `ssm_out` is K-quantized over blocks of 256 columns and a value head is 128 wide, so the qwen35 kernels'
      tiled order cannot be produced by permuting packed bytes: a stage must index grouped order itself.
    - Full attention: `attn_q` [2*heads*D, hidden] interleaves per head [query (D), output gate (D)];
      attention output is multiplied by sigmoid(gate). Per-head Q/K RMSNorm; RoPE over halves of the first
      `rope.dimension_count` (partial_rotary_factor * D) dims.
    - The norm before the MLP is `post_attention_norm` (not `ffn_norm`). RMSNorm weights are stored plus one
      (the converter adds transformers' zero-centred offset), except `ssm_norm`; `ssm_a` = -exp(A_log).
    - MoE in every layer: router `ffn_gate_inp` (F32), softmax, top k renormalized (`norm_topk_prob`), experts
      split gate/up/down (`_exps`), plus a shared expert (`_shexp`) times sigmoid(`ffn_gate_inp_shexp` . x),
      whose gate vector is [hidden] (F16 in the Q4_K_M artifact).
    """

    def geometry(self, config, header):
        c = config.get("text_config", config)
        heads, head_dim = c["num_attention_heads"], c["head_dim"]
        layers, interval = (
            c["num_hidden_layers"],
            c.get("full_attention_interval", 4),
        )
        Kh, Vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        Dk, Dv, conv_kernel = (
            c["linear_key_head_dim"],
            c["linear_value_head_dim"],
            c["linear_conv_kernel_dim"],
        )
        experts, top_k = c["num_experts"], c["num_experts_per_tok"]
        expert_ffn, shared_ffn = (
            c["moe_intermediate_size"],
            c["shared_expert_intermediate_size"],
        )
        conv = 2 * Kh * Dk + Vh * Dv
        types = c.get("layer_types") or [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(layers)
        ]
        t = header.tensors if header is not None else {}
        vocab = (
            t["token_embd.weight"].shape[0]
            if "token_embd.weight" in t
            else c["vocab_size"]
        )
        rope_parameters = c.get("rope_parameters") or {}
        rope_dims = int(
            head_dim
            * rope_parameters.get(
                "partial_rotary_factor", c.get("partial_rotary_factor", 1.0)
            )
        )
        return dict(
            layers=layers,
            hidden=c["hidden_size"],
            heads=heads,
            kv_heads=c["num_key_value_heads"],
            head_dim=head_dim,
            vocab=vocab,
            context=c.get("max_position_embeddings"),
            tied_embeddings=False,
            rope_theta=_rope_theta(c),
            rope_dims=rope_dims,
            eps=c.get("rms_norm_eps", 1e-6),
            attention_scale=head_dim**-0.5,
            layer_types=types,
            kv_layers=[
                i for i, kind in enumerate(types) if kind == "full_attention"
            ],
            linear_key_heads=Kh,
            linear_value_heads=Vh,
            linear_key_dim=Dk,
            linear_value_dim=Dv,
            conv_kernel=conv_kernel,
            conv_channels=conv,
            experts=experts,
            top_k=top_k,
            expert_ffn=expert_ffn,
            shared_ffn=shared_ffn,
            norm_topk=bool(c.get("norm_topk_prob", False)),
            value_order="grouped",
            layout="legacy_qkvz",
            # per DeltaNet layer and sequence: the recurrent state (float32) and the convolution's history
            state_bytes=4 * (Vh * Dk * Dv + (conv_kernel - 1) * conv),
            # per-token MLP scratch: the routed experts' gate/up rows (stage_memory's `intermediate`)
            intermediate=top_k * 2 * expert_ffn,
            # the widest per-token buffers besides it: the fused DeltaNet projection, the gated query, the
            # routed outputs, router logits and the shared expert's gate/up rows
            scratch_width=max(2 * Kh * Dk + 2 * Vh * Dv, 2 * heads * head_dim)
            + top_k * c["hidden_size"]
            + experts
            + 2 * shared_ffn,
        )

    def check(self, config, header):
        out = self.admit(config, header)
        if QWEN3NEXT_STAGE is None:
            out.append(
                finding(
                    "error",
                    "no WebGPU stage runs qwen3next yet (admission only: the artifact was checked, "
                    "not executed)",
                )
            )
        return out

    def admit(self, config, header):
        """The artifact's findings without the stage's: what the loader and the NumPy reference require."""
        out = []
        arch, c = header.architecture(), config.get("text_config", config)
        if arch != "qwen3next" or c.get("model_type") != "qwen3_next":
            out.append(
                finding(
                    "error",
                    f"GGUF architecture {arch!r} / config model_type {c.get('model_type')!r}: "
                    "need qwen3next / qwen3_next",
                )
            )
            return out
        g = self.geometry(config, header)
        if len(g["layer_types"]) != g["layers"] or set(g["layer_types"]) - {
            "linear_attention",
            "full_attention",
        }:
            out.append(
                finding(
                    "error",
                    f"layer types must give each of the {g['layers']} layers linear_attention "
                    "or full_attention",
                )
            )
        if not g["kv_layers"]:
            out.append(finding("error", "no full-attention layer"))
        if g["heads"] % g["kv_heads"] or g["heads"] // g["kv_heads"] > 16:
            out.append(
                finding(
                    "error",
                    f"{g['heads']} query heads over {g['kv_heads']} KV heads: need a whole group of at most 16",
                )
            )
        if g["linear_value_heads"] % g["linear_key_heads"]:
            out.append(
                finding(
                    "error",
                    f"{g['linear_value_heads']} DeltaNet value heads over {g['linear_key_heads']} key "
                    "heads: need a whole number per key head",
                )
            )
        if g["hidden"] % 256:
            out.append(
                finding(
                    "error",
                    f"hidden {g['hidden']} is not a multiple of 256 (K-quant blocks)",
                )
            )
        ffn_align = 32 if arch == "bienenelfe1" else 256
        for key in ("expert_ffn", "shared_ffn"):
            if g[key] % ffn_align:
                out.append(
                    finding(
                        "error",
                        f"{key} {g[key]} is not a multiple of {ffn_align}",
                    )
                )
        if (g["heads"] * g["head_dim"]) % 256 or (
            g["linear_value_heads"] * g["linear_value_dim"]
        ) % 256:
            out.append(
                finding(
                    "error",
                    "attention or DeltaNet value width is not a multiple of 256 (K-quant blocks)",
                )
            )
        if not 1 <= g["top_k"] <= 16 or g["experts"] < g["top_k"]:
            out.append(
                finding(
                    "error",
                    f"top {g['top_k']} of {g['experts']} experts: the router supports 1-16 of at least as many",
                )
            )
        if not g["norm_topk"]:
            out.append(
                finding(
                    "error",
                    "norm_topk_prob false: only renormalized top-k routing is admitted",
                )
            )
        if c.get("decoder_sparse_step", 1) != 1 or c.get("mlp_only_layers"):
            out.append(
                finding(
                    "error",
                    "dense MLP layers (decoder_sparse_step > 1 or mlp_only_layers) are not supported",
                )
            )
        if not g["shared_ffn"]:
            out.append(
                finding("error", "no shared expert: qwen3next layers have one")
            )
        if c.get("attention_bias") or c.get("mlp_bias"):
            out.append(
                finding("error", "attention/MLP biases are not supported")
            )
        if c.get("hidden_act", "silu") != "silu":
            out.append(
                finding(
                    "error",
                    f"activation {c.get('hidden_act')}: only SiLU (SwiGLU) is supported",
                )
            )
        if c.get("tie_word_embeddings", config.get("tie_word_embeddings")):
            out.append(finding("error", "tied embeddings are not supported"))
        if c.get("use_sliding_window"):
            out.append(
                finding("error", "sliding-window attention is not supported")
            )
        rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
        if (
            rope.get("rope_type") or rope.get("type") or "default"
        ) != "default":
            out.append(
                finding(
                    "error",
                    f"RoPE {rope}: only default (partial) RoPE is supported",
                )
            )
        if not 0 < g["rope_dims"] <= g["head_dim"] or g["rope_dims"] % 2:
            out.append(
                finding(
                    "error",
                    f"RoPE over {g['rope_dims']} of {g['head_dim']} dims: need an even count",
                )
            )
        for key, want in (
            ("block_count", g["layers"]),
            ("expert_count", g["experts"]),
            ("expert_used_count", g["top_k"]),
            ("expert_feed_forward_length", g["expert_ffn"]),
            ("expert_shared_feed_forward_length", g["shared_ffn"]),
            ("attention.head_count", g["heads"]),
            ("attention.head_count_kv", g["kv_heads"]),
            ("attention.key_length", g["head_dim"]),
            ("attention.value_length", g["head_dim"]),
            ("rope.dimension_count", g["rope_dims"]),
            ("ssm.conv_kernel", g["conv_kernel"]),
            ("ssm.state_size", g["linear_key_dim"]),
            ("ssm.group_count", g["linear_key_heads"]),
            ("ssm.time_step_rank", g["linear_value_heads"]),
            (
                "ssm.inner_size",
                g["linear_value_heads"] * g["linear_value_dim"],
            ),
        ):
            if header.get(key) is not None and int(header.get(key)) != want:
                out.append(
                    finding(
                        "error",
                        f"GGUF {key} {header.get(key)} differs from the config's {want}",
                    )
                )
        out += _qwen3next_tensor_findings(header, g)
        if g["context"] and g["context"] > 32768:
            out.append(
                finding(
                    "note",
                    f"context {g['context']}: serving capacity is set per bundle; only the "
                    f"{len(g['kv_layers'])} full-attention layers keep a KV cache",
                )
            )
        return out


def _qwen3next_tensor_findings(header, g):
    out, t = [], header.tensors
    H, D, E = g["hidden"], g["head_dim"], g["experts"]
    Kh, Vh, Dk, Dv = (
        g["linear_key_heads"],
        g["linear_value_heads"],
        g["linear_key_dim"],
        g["linear_value_dim"],
    )
    F, S = g["expert_ffn"], g["shared_ffn"]

    def need(name, shape, allowed=PACKED):
        if name not in t:
            out.append(finding("error", f"missing tensor {name}"))
            return
        if t[name].shape != shape:
            out.append(
                finding(
                    "error", f"{name}: shape {t[name].shape}, expected {shape}"
                )
            )
        if t[name].kind not in allowed:
            out.append(
                finding(
                    "error",
                    f"{name}: type {t[name].kind} is not one of {sorted(allowed)}",
                )
            )

    need("token_embd.weight", (g["vocab"], H))
    need("output.weight", (g["vocab"], H))
    need("output_norm.weight", (H,), {"F32"})
    common = {
        "attn_norm.weight": ((H,), {"F32"}),
        "post_attention_norm.weight": ((H,), {"F32"}),
        "ffn_gate_inp.weight": ((E, H), {"F32"}),
        "ffn_gate_exps.weight": ((E, F, H), FAST),
        "ffn_up_exps.weight": ((E, F, H), FAST),
        "ffn_down_exps.weight": ((E, H, F), FAST),
        "ffn_gate_shexp.weight": ((S, H), PACKED),
        "ffn_up_shexp.weight": ((S, H), PACKED),
        "ffn_down_shexp.weight": ((H, S), PACKED),
        "ffn_gate_inp_shexp.weight": ((H,), {"F32", "F16"}),
    }
    linear = {
        "ssm_in.weight": ((2 * Kh * Dk + 2 * Vh * Dv, H), PACKED),
        "ssm_ba.weight": ((2 * Vh, H), PACKED),
        "ssm_conv1d.weight": ((g["conv_channels"], g["conv_kernel"]), {"F32"}),
        "ssm_a": ((Vh,), {"F32"}),
        "ssm_dt.bias": ((Vh,), {"F32"}),
        "ssm_norm.weight": ((Dv,), {"F32"}),
        "ssm_out.weight": ((H, Vh * Dv), PACKED),
    }
    full = {
        "attn_q.weight": ((2 * g["heads"] * D, H), PACKED),
        "attn_k.weight": ((g["kv_heads"] * D, H), PACKED),
        "attn_v.weight": ((g["kv_heads"] * D, H), PACKED),
        "attn_output.weight": ((H, g["heads"] * D), PACKED),
        "attn_q_norm.weight": ((D,), {"F32"}),
        "attn_k_norm.weight": ((D,), {"F32"}),
    }
    split = sorted(
        {n.split(".", 2)[-1] for n in t if n.startswith("blk.")}
        & {"attn_qkv.weight", "attn_gate.weight"}
    )
    if split:
        out.append(
            finding(
                "error",
                f"split DeltaNet tensors {split} (newer llama.cpp layout): only the legacy fused "
                "ssm_in / ssm_ba layout is admitted",
            )
        )
    for i, kind in enumerate(g["layer_types"]):
        layer = dict(common, **(full if kind == "full_attention" else linear))
        for name, (shape, allowed) in layer.items():
            need(f"blk.{i}.{name}", shape, allowed)
        extra = sorted(
            n.split(".", 2)[-1]
            for n in t
            if n.startswith(f"blk.{i}.") and n.split(".", 2)[-1] not in layer
        )
        if extra:
            out.append(
                finding(
                    "error",
                    f"layer {i} ({kind}) tensors the stage would ignore: {extra}",
                )
            )
    return out
