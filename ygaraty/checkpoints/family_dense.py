"""Dense, Qwen3.5, and Qwen4 checkpoint family validators."""

import json

from .family_base import PACKED, Family, finding

class Qwen35(Family):
    def check(self, config, header):
        import tempfile
        from ygaraty.checkpoints.qwen35_gguf import WebGPUConfig

        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(config, f)
            f.flush()
            try:
                WebGPUConfig.from_file(f.name)
            except ValueError as error:
                return [finding("error", str(error))]
        return []

    def geometry(self, config, header):
        text = config.get("text_config", config)
        layers = text["num_hidden_layers"]
        conv = (
            2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
            + text["linear_num_value_heads"] * text["linear_value_head_dim"]
        )
        return dict(
            layers=layers,
            hidden=text["hidden_size"],
            intermediate=text["intermediate_size"],
            heads=text["num_attention_heads"],
            kv_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            vocab=header.tensors["token_embd.weight"].shape[0],
            context=header.get("context_length"),
            tied_embeddings="output.weight" not in header.tensors,
            # only the full-attention layers keep a KV cache; the DeltaNet layers a fixed state
            kv_layers=[i for i in range(layers) if i % 4 == 3],
            state_bytes=4
            * (
                text["linear_num_value_heads"]
                * text["linear_key_head_dim"]
                * text["linear_value_head_dim"]
                + 3 * conv
            ),
            scratch_width=2 * conv,
        )


DENSE_ARCHITECTURES = {
    "llama": "llama",
    "granite": "granite",
    "mistral": "mistral",
    "phi3": "phi3",
}  # GGUF arch -> config model_type
FUSED_ARCHITECTURES = {
    "phi3"
}  # attn_qkv = [q; k; v] and ffn_up = [gate; up] rows (transformers' qkv_proj, gate_up_proj)
HALVES_ARCHITECTURES = {
    "phi3"
}  # Q/K rows stored as transformers has them: RoPE rotates (i, i + d/2), not (2i, 2i+1)


class Dense(Family):
    def geometry(self, config, header):
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        return dict(
            layers=config["num_hidden_layers"],
            hidden=hidden,
            intermediate=config["intermediate_size"],
            heads=heads,
            kv_heads=config.get("num_key_value_heads", heads),
            head_dim=config.get("head_dim") or hidden // heads,
            vocab=config["vocab_size"],
            context=config.get("max_position_embeddings"),
            tied_embeddings=bool(config.get("tie_word_embeddings", False)),
            rope_theta=_rope_theta(config),
            eps=config.get("rms_norm_eps", 1e-5),
            attention_scale=header.get("attention.scale")
            or (config.get("head_dim") or hidden // heads) ** -0.5,
            rope_pairs="halves"
            if header.architecture() in HALVES_ARCHITECTURES
            else "adjacent",
        )

    def check(self, config, header):
        out = []
        arch = header.architecture()
        if config.get("model_type") != DENSE_ARCHITECTURES.get(arch):
            out.append(
                finding(
                    "error",
                    f"config model_type {config.get('model_type')!r} does not match GGUF architecture {arch!r}",
                )
            )
        g = self.geometry(config, header)
        if g["head_dim"] not in (64, 128):
            out.append(
                finding(
                    "error",
                    f"head_dim {g['head_dim']}: the dense stage supports 64 or 128",
                )
            )
        if g["heads"] % g["kv_heads"] or g["heads"] // g["kv_heads"] > 8:
            out.append(
                finding(
                    "error",
                    f"{g['heads']} query heads over {g['kv_heads']} KV heads: need a whole group of at most 8",
                )
            )
        if g["hidden"] != g["heads"] * g["head_dim"]:
            out.append(
                finding(
                    "error",
                    "attention width (heads x head_dim) differs from the hidden width",
                )
            )
        for key in ("hidden", "intermediate"):
            if g[key] % 256:
                out.append(
                    finding(
                        "error",
                        f"{key} {g[key]} is not a multiple of 256 (K-quant blocks)",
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
        rope = (
            config.get("rope_parameters") or config.get("rope_scaling") or {}
        )
        if (
            rope.get("rope_type") or rope.get("type") or "default"
        ) != "default":
            out.append(
                finding(
                    "error",
                    f"RoPE scaling {rope}: only default RoPE is supported",
                )
            )
        if config.get("sliding_window"):
            out.append(
                finding("error", "sliding-window attention is not supported")
            )
        for key in ("embedding_scale", "residual_scale", "logit_scale"):
            value = header.get(key)
            if value is not None and abs(value - 1.0) > 1e-6:
                out.append(
                    finding(
                        "error",
                        f"GGUF {arch}.{key} = {value}: the dense stage requires 1",
                    )
                )
        if header.get("rope.dimension_count", g["head_dim"]) != g["head_dim"]:
            out.append(finding("error", "partial RoPE is not supported"))
        if int(header.get("block_count")) != g["layers"]:
            out.append(
                finding(
                    "error",
                    "GGUF block count differs from config num_hidden_layers",
                )
            )
        out += _tensor_findings(header, g, fused=arch in FUSED_ARCHITECTURES)
        if g["context"] and g["context"] > 32768:
            out.append(
                finding(
                    "note",
                    f"context {g['context']}: serving capacity is set per bundle (prompt + generated), "
                    "and KV memory grows with it",
                )
            )
        return out


def _rope_theta(config):
    rope = config.get("rope_parameters") or {}
    return float(rope.get("rope_theta", config.get("rope_theta", 10000.0)))


def _tensor_findings(header, g, fused=False):
    out, t = [], header.tensors
    hidden, ffn, kv = (
        g["hidden"],
        g["intermediate"],
        g["kv_heads"] * g["head_dim"],
    )
    matrices = (
        (
            ("attn_qkv.weight", (hidden + 2 * kv, hidden)),
            ("ffn_up.weight", (2 * ffn, hidden)),
        )
        if fused
        else (
            ("attn_q.weight", (hidden, hidden)),
            ("attn_k.weight", (kv, hidden)),
            ("attn_v.weight", (kv, hidden)),
            ("ffn_gate.weight", (ffn, hidden)),
            ("ffn_up.weight", (ffn, hidden)),
        )
    )
    matrices += (
        ("attn_output.weight", (hidden, hidden)),
        ("ffn_down.weight", (hidden, ffn)),
    )

    def need(name, shape, floats=False):
        if name not in t:
            out.append(finding("error", f"missing tensor {name}"))
            return
        if t[name].shape != shape:
            out.append(
                finding(
                    "error", f"{name}: shape {t[name].shape}, expected {shape}"
                )
            )
        allowed = {"F32"} if floats else PACKED
        if t[name].kind not in allowed:
            out.append(
                finding(
                    "error",
                    f"{name}: type {t[name].kind} is not decoded by the WebGPU kernels ({sorted(allowed)})",
                )
            )

    vocab = (
        t["token_embd.weight"].shape[0]
        if "token_embd.weight" in t
        else g["vocab"]
    )
    need("token_embd.weight", (vocab, hidden))
    if "output.weight" in t:
        need("output.weight", (vocab, hidden))
    elif not g["tied_embeddings"]:
        out.append(
            finding("error", "missing output.weight in an untied model")
        )
    need("output_norm.weight", (hidden,), floats=True)
    for i in range(g["layers"]):
        p = f"blk.{i}."
        for name, shape in matrices:
            need(p + name, shape)
        for name in ("attn_norm.weight", "ffn_norm.weight"):
            need(p + name, (hidden,), floats=True)
    extra = sorted(
        {n.split(".", 2)[-1] for n in t if n.startswith("blk.")}
        - {name for name, _ in matrices}
        - {"attn_norm.weight", "ffn_norm.weight"}
    )
    if extra:
        out.append(
            finding(
                "error", f"layer tensors the dense stage would ignore: {extra}"
            )
        )
    return out


class Qwen4(Family):
    """Keep the new architecture separate from the Qwen3.5 DeltaNet path."""

    def check(self, config, header):
        return [finding("error", "Qwen4 uses native WebGPU contributors: "
                        "run 'ygaraty launch qwen4-35B-A3B'. Browser launch "
                        "bundles are not supported for this family yet.")]
