"""Direct-safetensors StageImageV2 compiler for Meta Muse-Glimmer-1.5-30B-NVFP4.

Architecture (`muse_glimmer` / `MuseGlimmerForConditionalGeneration`):
  - 52-layer dense causal transformer, hidden = 6656, intermediate = 19968 (SwiGLU),
    32 Q heads / 2 KV heads (GQA 16:1), head_dim = 128, vocab = 202,048.
  - 3:1 hybrid attention: 3 sliding-window (window = 2048) RoPE (theta = 500,000)
    layers followed by 1 global NoPE (layer_rope_theta = 0) full-attention layer.
  - Weightless FP32 per-head QK RMSNorm + query scaling by `qk_scale_factor / sqrt(head_dim)`.
  - Gated attention output: `attn_out * sigmoid(self_attn.gate_proj(h))` before `o_proj`.
  - 4 BF16 RMSNorms per layer: `input_layernorm` (`rms_norm_eps=1e-5`),
    `post_attention_layernorm` (`post_norm_eps=1e-8`), `pre_feedforward_layernorm` (`1e-5`),
    `post_feedforward_layernorm` (`1e-8`).
  - Final logit scaling (`output_multiplier`) + tanh softcapping (`final_logit_softcapping=20.0`).
  - ModelOpt NVFP4 weights (`weight` U8 E2M1 + `weight_scale` F8_E4M3 per-16 + `weight_scale_2` F32)
    executed as W4A16 on Apple Silicon / Metal and Vulkan contributors.
"""

from __future__ import annotations

import copy
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ygaraty.backends.webgpu.checkpoints.safetensors_index import read_safetensors_dir
from ygaraty.compiler.kernel_registry import link_stage_image
from ygaraty.compiler.stage_ir import StageImageV2Builder, _ceildiv


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def inspect_muse_glimmer_safetensors(
    path: str | Path, *, context: int = 8192
) -> dict[str, Any]:
    """Read sharded `.safetensors` headers + `config.json` into a StageImageV2 manifest."""
    ckpt = read_safetensors_dir(path)
    root_cfg = ckpt.config
    model_type = str(root_cfg.get("model_type", ""))
    if model_type not in ("muse_glimmer", "muse_glimmer_text"):
        raise ValueError(f"Expected muse_glimmer checkpoint, got model_type={model_type!r}")

    tcfg = root_cfg.get("text_config") if isinstance(root_cfg.get("text_config"), dict) else root_cfg
    layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    intermediate = int(tcfg["intermediate_size"])
    heads = int(tcfg["num_attention_heads"])
    kv_heads = int(tcfg["num_key_value_heads"])
    head_dim = int(tcfg.get("head_dim", hidden // heads))
    vocab = int(tcfg["vocab_size"])
    window = int(tcfg.get("sliding_window", 2048))
    rms_norm_eps = float(tcfg.get("rms_norm_eps", 1e-5))
    post_norm_eps = float(tcfg.get("post_norm_eps", 1e-8))
    qk_scale_factor = float(tcfg.get("qk_scale_factor", 3.87))
    output_multiplier = float(tcfg.get("output_multiplier", 1.0))
    softcap = float(tcfg.get("final_logit_softcapping", 20.0))

    raw_layer_types = tcfg.get("layer_types")
    if isinstance(raw_layer_types, list) and len(raw_layer_types) == layers:
        sliding = [str(lt) == "sliding_attention" for lt in raw_layer_types]
    else:
        sliding = [(i % 4) != 3 for i in range(layers)]

    raw_rope_theta = tcfg.get("layer_rope_theta")
    default_theta = float((tcfg.get("rope_parameters") or {}).get("rope_theta", 500000.0))
    if isinstance(raw_rope_theta, list) and len(raw_rope_theta) == layers:
        layer_rope_theta = [float(v) for v in raw_rope_theta]
    else:
        layer_rope_theta = [default_theta if sliding[i] else 0.0 for i in range(layers)]

    tensors = {
        name: {
            "shard": int(t.shard),
            "path": t.path,
            "offset": int(t.offset),
            "nbytes": int(t.nbytes),
            "shape": list(t.shape),
            "kind": t.dtype,
            "dtype": t.dtype,
        }
        for name, t in ckpt.tensors.items()
    }

    cfg = {
        "family": "muse_glimmer",
        "format": "safetensors",
        "quant_method": "nvfp4",
        "layers": layers,
        "hidden": hidden,
        "intermediate": intermediate,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "vocab": vocab,
        "window": window,
        "sliding": sliding,
        "layer_rope_theta": layer_rope_theta,
        "rope_base": default_theta,
        "rms_norm_eps": rms_norm_eps,
        "post_norm_eps": post_norm_eps,
        "qk_scale_factor": qk_scale_factor,
        "output_multiplier": output_multiplier,
        "final_logit_softcapping": softcap,
        "bos_token_id": int(tcfg.get("bos_token_id", 200000)),
        "eos_token_id": int(tcfg.get("eos_token_id", 200001)),
        "pad_token_id": int(tcfg.get("pad_token_id", 200018)),
        "image_token_id": int(root_cfg.get("image_token_id", 200092)),
        "video_token_id": int(root_cfg.get("video_token_id", 200091)),
        "context": int(context),
        "recurrent": [False] * layers,
        "hc": 1,
    }
    return {
        "paths": [str(p) for p in ckpt.paths],
        "root": str(ckpt.root),
        "config": cfg,
        "tensors": tensors,
    }


def lower_muse_glimmer_to_stage_ir(
    manifest: Mapping[str, Any],
    *,
    first: int = 0,
    last: int | None = None,
    context: int | None = None,
    batch_sizes: tuple[int, ...] = (2, 4, 8, 16, 32),
    admission: Mapping[str, Any] | None = None,
    use_sg_gemm: bool = False,
    use_tensor_gemm: bool = False,
    dflash_tap_layers: tuple[int, ...] = (),
    verify_batches: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Lower a Muse-Glimmer NVFP4 stage slice `[first, last)` to portable StageImageV2."""
    cfg = manifest["config"]
    tensors = manifest["tensors"]
    paths = [str(Path(p).name) for p in manifest.get("paths", ())]
    num_layers = int(cfg["layers"])
    last = num_layers if last is None else int(last)
    if not 0 <= first < last <= num_layers:
        raise ValueError(f"Invalid layer range [{first}, {last}) for {num_layers} layers")

    ctx = int(context if context is not None else cfg.get("context", 8192))
    hidden = int(cfg["hidden"])
    intermediate = int(cfg["intermediate"])
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab"])
    window = int(cfg.get("window", 2048))
    sliding = list(cfg.get("sliding") or [(i % 4) != 3 for i in range(num_layers)])
    layer_rope_theta = list(
        cfg.get("layer_rope_theta")
        or [float(cfg.get("rope_base", 500000.0)) if sliding[i] else 0.0 for i in range(num_layers)]
    )
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))
    post_norm_eps = float(cfg.get("post_norm_eps", 1e-8))
    qk_scale_factor = float(cfg.get("qk_scale_factor", 3.87))
    qk_scale = qk_scale_factor / math.sqrt(float(head_dim))
    output_multiplier = float(cfg.get("output_multiplier", 1.0))
    softcap = float(cfg.get("final_logit_softcapping", 20.0))

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    active_batches = tuple(t for t in batch_sizes if t > 1)
    active_verify = tuple(t for t in verify_batches if t > 1) if last == num_layers else ()
    max_t = max((1, *active_batches, *active_verify))
    max_head_t = max((1, *active_verify))
    tap_map = {int(lid): idx for idx, lid in enumerate(dflash_tap_layers)}
    n_taps = len(dflash_tap_layers)

    builder = StageImageV2Builder(
        manifest,
        target="portable-ir-v2",
        layers=(first, last),
        capacity=ctx,
        vocab=vocab,
    )

    if admission:
        from ygaraty.backends.native.tape_stage import add_admission
        add_admission(builder, admission)

    def _st(buf_name: str, tensor_name: str) -> str:
        if buf_name in builder.names:
            return buf_name
        if tensor_name not in tensors:
            raise KeyError(f"Missing required Muse-Glimmer tensor: {tensor_name}")
        meta = tensors[tensor_name]
        shard = int(meta["shard"])
        shard_path = str(meta.get("path") or (paths[shard] if shard < len(paths) else paths[0]))
        builder.safetensors_buffer(
            buf_name,
            shard=shard,
            path=shard_path,
            tensor=tensor_name,
            offset=int(meta["offset"]),
            length=int(meta["nbytes"]),
            dtype=str(meta.get("dtype", meta.get("kind", "U8"))),
        )
        return buf_name

    def _nvfp4_triplet(prefix: str, key: str) -> tuple[str, str, str]:
        w = _st(f"w_{key}", f"{prefix}.weight")
        s = _st(f"s_{key}", f"{prefix}.weight_scale")
        s2 = _st(f"s2_{key}", f"{prefix}.weight_scale_2")
        return w, s, s2

    # Wire & scratch buffers (sized for max_t)
    builder.buffer("ids", max(512, max_t) * 4)
    builder.buffer("x", max_t * hidden * 4)
    builder.buffer("h", max_t * hidden * 4)
    builder.buffer("q_buf", max_t * q_dim * 4)
    builder.buffer("k_buf", max_t * kv_dim * 4)
    builder.buffer("v_buf", max_t * kv_dim * 4)
    builder.buffer("gate_buf", max_t * q_dim * 4)
    builder.buffer("attn_out", max_t * q_dim * 4)
    builder.buffer("branch_out", max_t * hidden * 4)
    builder.buffer("mlp_act", max_t * intermediate * 4)
    if n_taps > 0:
        builder.buffer("dflash_feat", max_t * n_taps * hidden * 4)
    if last == num_layers:
        builder.buffer("logits", max_head_t * vocab * 4)
        builder.buffer("token", max(16, max_head_t * 4))

    # Per-layer FP16 KV caches
    kv_buffers: dict[int, tuple[str, str, int, int]] = {}
    for layer in range(first, last):
        is_sliding = bool(sliding[layer])
        eff_window = window if is_sliding else 0
        slots = min(window, ctx) if is_sliding else ctx
        kv_bytes = kv_heads * slots * head_dim * 2
        k_name = f"k_cache_{layer}"
        v_name = f"v_cache_{layer}"
        builder.buffer(k_name, kv_bytes)
        builder.buffer(v_name, kv_bytes)
        builder.mark_reset(k_name)
        builder.mark_reset(v_name)
        kv_buffers[layer] = (k_name, v_name, eff_window, slots)

    def _emit_program(seq_len: int, *, include_head: bool, all_head_tokens: bool = False) -> list[dict[str, Any]]:
        prog: list[dict[str, Any]] = []
        builder.begin_batch(prog)

        def _emit_gemm(w: str, s: str, s2: str, src: str, dst: str, rows: int, cols: int) -> None:
            if seq_len == 1:
                builder.emit_dispatch(
                    "muse_matvec_nvfp4",
                    [w, s, s2, src, dst],
                    (_ceildiv(rows, 4), 1, 1),
                    push=[rows, cols, 1, rows],
                )
            elif use_tensor_gemm:
                if seq_len <= 8:
                    builder.emit_dispatch(
                        "muse_gemm_tensor_nvfp4_b8",
                        [w, s, s2, src, dst],
                        (_ceildiv(rows, 64), _ceildiv(seq_len, 8), 1),
                        push=[rows, cols, seq_len, rows],
                    )
                else:
                    builder.emit_dispatch(
                        "muse_gemm_tensor_nvfp4",
                        [w, s, s2, src, dst],
                        (_ceildiv(rows, 64), _ceildiv(seq_len, 16), 1),
                        push=[rows, cols, seq_len, rows],
                    )
            elif use_sg_gemm:
                builder.emit_dispatch(
                    "muse_gemm_sg_nvfp4",
                    [w, s, s2, src, dst],
                    (_ceildiv(rows, 64), _ceildiv(seq_len, 16), 1),
                    push=[rows, cols, seq_len, rows],
                )
            else:
                builder.emit_dispatch(
                    "muse_gemm_nvfp4",
                    [w, s, s2, src, dst],
                    (_ceildiv(rows, 4), _ceildiv(seq_len, 8), 1),
                    push=[rows, cols, seq_len, rows],
                )

        if first == 0:
            ew, es, es2 = _nvfp4_triplet("model.language_model.embed_tokens", "embed")
            builder.emit_dispatch(
                "muse_embed_nvfp4",
                ["ids", ew, es, es2, "x"],
                (seq_len, 1, 1),
                push=[hidden, seq_len, _f32_bits(rms_norm_eps), 0],
            )

        for layer in range(first, last):
            lp = f"model.language_model.layers.{layer}"
            k_name, v_name, eff_window, slots = kv_buffers[layer]
            theta = float(layer_rope_theta[layer])
            use_rope = 1 if theta > 0.0 else 0

            # 1. Pre-attention BF16 RMSNorm
            in_norm = _st(f"in_norm_{layer}", f"{lp}.input_layernorm.weight")
            builder.emit_dispatch(
                "muse_rms_norm_bf16",
                ["x", in_norm, "h"],
                (seq_len, 1, 1),
                push=[hidden, seq_len, _f32_bits(rms_norm_eps), 0],
            )

            # 2. Q, K, V, Gate NVFP4 projections
            qw, qs, qs2 = _nvfp4_triplet(f"{lp}.self_attn.q_proj", f"l{layer}_q_proj")
            kw, ks, ks2 = _nvfp4_triplet(f"{lp}.self_attn.k_proj", f"l{layer}_k_proj")
            vw, vs, vs2 = _nvfp4_triplet(f"{lp}.self_attn.v_proj", f"l{layer}_v_proj")
            agw, ags, ags2 = _nvfp4_triplet(f"{lp}.self_attn.gate_proj", f"l{layer}_gate_proj")
            if seq_len > 1 and (use_sg_gemm or use_tensor_gemm):
                _emit_gemm(qw, qs, qs2, "h", "q_buf", q_dim, hidden)
                _emit_gemm(kw, ks, ks2, "h", "k_buf", kv_dim, hidden)
                _emit_gemm(vw, vs, vs2, "h", "v_buf", kv_dim, hidden)
                _emit_gemm(agw, ags, ags2, "h", "gate_buf", q_dim, hidden)
            else:
                qkvg_rows = 2 * q_dim + 2 * kv_dim
                builder.emit_dispatch(
                    "muse_qkvg_nvfp4",
                    [qw, qs, qs2, kw, ks, ks2, vw, vs, vs2, agw, ags, ags2, "h", "q_buf", "k_buf", "v_buf", "gate_buf"],
                    (_ceildiv(qkvg_rows, 4), _ceildiv(seq_len, 8), 1),
                    push=[q_dim, kv_dim, hidden, seq_len],
                )

            # 3. Weightless FP32 QK-Norm + qk_scale + optional RoPE + FP16 KV cache write
            builder.emit_dispatch(
                "muse_qkv_prep",
                ["q_buf", "k_buf", "v_buf", k_name, v_name],
                (heads + kv_heads, seq_len, 1),
                push=[
                    heads,
                    kv_heads,
                    head_dim,
                    0,  # patched by "position"
                    seq_len,
                    eff_window,
                    slots,
                    use_rope,
                    _f32_bits(rms_norm_eps),
                    _f32_bits(qk_scale),
                    _f32_bits(theta if use_rope else 1.0),
                    0,
                ],
                push_patches=[(3, "position")],
            )

            # 4. Causal GQA Attention + Fused Sigmoid Gate
            builder.emit_dispatch(
                "muse_attn_gated",
                ["q_buf", "gate_buf", k_name, v_name, "attn_out"],
                (heads, seq_len, 1),
                push=[
                    heads,
                    kv_heads,
                    head_dim,
                    0,  # patched by "position"
                    seq_len,
                    eff_window,
                    slots,
                    0,
                ],
                push_patches=[(3, "position")],
            )

            # 5. Output projection + Post-attention sandwich norm + residual add
            ow, os_, os2 = _nvfp4_triplet(f"{lp}.self_attn.o_proj", f"l{layer}_o_proj")
            _emit_gemm(ow, os_, os2, "attn_out", "branch_out", hidden, q_dim)
            post_attn_norm = _st(f"post_attn_norm_{layer}", f"{lp}.post_attention_layernorm.weight")
            builder.emit_dispatch(
                "muse_rms_norm_add_bf16",
                ["branch_out", post_attn_norm, "x"],
                (seq_len, 1, 1),
                push=[hidden, seq_len, _f32_bits(post_norm_eps), 0],
            )

            # 6. Pre-FFN BF16 RMSNorm
            pre_ffn_norm = _st(f"pre_ffn_norm_{layer}", f"{lp}.pre_feedforward_layernorm.weight")
            builder.emit_dispatch(
                "muse_rms_norm_bf16",
                ["x", pre_ffn_norm, "h"],
                (seq_len, 1, 1),
                push=[hidden, seq_len, _f32_bits(rms_norm_eps), 0],
            )

            # 7. Fused SwiGLU MLP (NVFP4 gate_proj + up_proj + SiLU*mul, then down_proj)
            gw, gs, gs2 = _nvfp4_triplet(f"{lp}.mlp.gate_proj", f"l{layer}_mlp_gate")
            uw, us, us2 = _nvfp4_triplet(f"{lp}.mlp.up_proj", f"l{layer}_mlp_up")
            dw, ds, ds2 = _nvfp4_triplet(f"{lp}.mlp.down_proj", f"l{layer}_mlp_down")
            if seq_len == 1:
                builder.emit_dispatch(
                    "muse_mlp_gate_up_swiglu_nvfp4",
                    [gw, gs, gs2, uw, us, us2, "h", "mlp_act"],
                    (_ceildiv(intermediate, 4), 1, 1),
                    push=[intermediate, hidden, 1, intermediate],
                )
            elif use_tensor_gemm:
                if seq_len <= 8:
                    builder.emit_dispatch(
                        "muse_mlp_gate_up_swiglu_tensor_nvfp4_b8",
                        [gw, gs, gs2, uw, us, us2, "h", "mlp_act"],
                        (_ceildiv(intermediate, 32), _ceildiv(seq_len, 8), 1),
                        push=[intermediate, hidden, seq_len, intermediate],
                    )
                else:
                    builder.emit_dispatch(
                        "muse_mlp_gate_up_swiglu_tensor_nvfp4",
                        [gw, gs, gs2, uw, us, us2, "h", "mlp_act"],
                        (_ceildiv(intermediate, 32), _ceildiv(seq_len, 16), 1),
                        push=[intermediate, hidden, seq_len, intermediate],
                    )
            elif use_sg_gemm:
                builder.emit_dispatch(
                    "muse_mlp_gate_up_swiglu_sg_nvfp4",
                    [gw, gs, gs2, uw, us, us2, "h", "mlp_act"],
                    (_ceildiv(intermediate, 32), _ceildiv(seq_len, 16), 1),
                    push=[intermediate, hidden, seq_len, intermediate],
                )
            else:
                builder.emit_dispatch(
                    "muse_mlp_gate_up_swiglu_gemm_nvfp4",
                    [gw, gs, gs2, uw, us, us2, "h", "mlp_act"],
                    (_ceildiv(intermediate, 4), _ceildiv(seq_len, 8), 1),
                    push=[intermediate, hidden, seq_len, intermediate],
                )
            _emit_gemm(dw, ds, ds2, "mlp_act", "branch_out", hidden, intermediate)

            # 8. Post-FFN sandwich norm + residual add
            post_ffn_norm = _st(f"post_ffn_norm_{layer}", f"{lp}.post_feedforward_layernorm.weight")
            builder.emit_dispatch(
                "muse_rms_norm_add_bf16",
                ["branch_out", post_ffn_norm, "x"],
                (seq_len, 1, 1),
                push=[hidden, seq_len, _f32_bits(post_norm_eps), 0],
            )
            if layer in tap_map:
                builder.emit_dispatch(
                    "muse_tap_copy",
                    ["x", "dflash_feat"],
                    (_ceildiv(seq_len * hidden, 256), 1, 1),
                    push=[seq_len, hidden, n_taps, tap_map[layer]],
                )

        if include_head and last == num_layers:
            # Final norm + lm_head + logit scaling + softcap + GPU argmax
            final_norm = _st("final_norm", "model.language_model.norm.weight")
            head_t = seq_len if all_head_tokens else 1
            x_slice = (
                {"x": ((seq_len - 1) * hidden * 4, hidden * 4)}
                if (seq_len > 1 and not all_head_tokens)
                else None
            )
            builder.emit_dispatch(
                "muse_rms_norm_bf16",
                ["x", final_norm, "h"],
                (head_t, 1, 1),
                slices=x_slice,
                push=[hidden, head_t, _f32_bits(rms_norm_eps), 0],
            )
            lw, ls, ls2 = _nvfp4_triplet("lm_head", "lm_head")
            if head_t == 1:
                builder.emit_dispatch(
                    "muse_matvec_nvfp4",
                    [lw, ls, ls2, "h", "logits"],
                    (_ceildiv(vocab, 4), 1, 1),
                    push=[vocab, hidden, 1, vocab],
                )
            elif use_tensor_gemm:
                if head_t <= 8:
                    builder.emit_dispatch(
                        "muse_gemm_tensor_nvfp4_b8",
                        [lw, ls, ls2, "h", "logits"],
                        (_ceildiv(vocab, 64), _ceildiv(head_t, 8), 1),
                        push=[vocab, hidden, head_t, vocab],
                    )
                else:
                    builder.emit_dispatch(
                        "muse_gemm_tensor_nvfp4",
                        [lw, ls, ls2, "h", "logits"],
                        (_ceildiv(vocab, 64), _ceildiv(head_t, 16), 1),
                        push=[vocab, hidden, head_t, vocab],
                    )
            elif use_sg_gemm:
                builder.emit_dispatch(
                    "muse_gemm_sg_nvfp4",
                    [lw, ls, ls2, "h", "logits"],
                    (_ceildiv(vocab, 64), _ceildiv(head_t, 16), 1),
                    push=[vocab, hidden, head_t, vocab],
                )
            else:
                builder.emit_dispatch(
                    "muse_gemm_nvfp4",
                    [lw, ls, ls2, "h", "logits"],
                    (_ceildiv(vocab, 4), _ceildiv(head_t, 8), 1),
                    push=[vocab, hidden, head_t, vocab],
                )
            builder.emit_dispatch(
                "muse_logit_scale_softcap",
                ["logits"],
                (_ceildiv(head_t * vocab, 128), 1, 1),
                push=[head_t * vocab, _f32_bits(output_multiplier), _f32_bits(softcap), 0],
            )
            builder.emit_dispatch(
                "muse_argmax",
                ["logits", "token"],
                (head_t, 1, 1),
                push=[vocab, head_t, 0, 0],
            )
            if head_t == 1:
                builder.emit_sample("logits", "token", vocab=vocab, mode="top_k_top_p")

        return prog

    # Program 0: decode (T=1, with head if last stage)
    decode_program = _emit_program(1, include_head=True)
    builder.data["programs"].append(decode_program)

    # Prefill programs (without lm_head on intermediate prompt tokens)
    builder.data["prefillSingle"] = copy.deepcopy(_emit_program(1, include_head=False))
    if active_batches:
        prefill_batches: dict[str, int] = {}
        for t in active_batches:
            prefill_batches[str(t)] = len(builder.data["programs"])
            builder.data["programs"].append(_emit_program(t, include_head=False))
        builder.data["prefillBatches"] = prefill_batches
    if active_verify:
        verify_map: dict[str, int] = {}
        for t in active_verify:
            verify_map[str(t)] = len(builder.data["programs"])
            builder.data["programs"].append(_emit_program(t, include_head=True, all_head_tokens=True))
        builder.data["verifyBatches"] = verify_map
    if n_taps > 0:
        builder.data["dflashFeat"] = builder.names["dflash_feat"]

    if first == 0:
        builder.data["input"] = builder.names["ids"]
    else:
        builder.data["input"] = builder.names["x"]
    if last == num_layers:
        builder.data["output"] = builder.names["token"]
        builder.data["logits"] = builder.names["logits"]
    else:
        builder.data["output"] = builder.names["x"]

    from ygaraty.compiler.stage_ir import validate_stage_image
    validate_stage_image(builder.data)
    return builder.data


def compile_muse_glimmer_stage(
    manifest: Mapping[str, Any],
    first: int = 0,
    last: int | None = None,
    *,
    target: str = "metal",
    context: int | None = None,
    batch_sizes: tuple[int, ...] = (2, 4, 8, 16, 32),
    admission: Mapping[str, Any] | None = None,
    compile_spirv: bool = False,
    use_tensor_gemm: bool = False,
    dflash_tap_layers: tuple[int, ...] = (),
    verify_batches: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Compile and link a Muse-Glimmer-1.5 NVFP4 stage slice to a StageImageV2."""
    ir = lower_muse_glimmer_to_stage_ir(
        manifest,
        first=first,
        last=last,
        context=context,
        batch_sizes=batch_sizes,
        admission=admission,
        use_sg_gemm=(target == "metal" and not use_tensor_gemm),
        use_tensor_gemm=(target == "metal" and use_tensor_gemm),
        dflash_tap_layers=dflash_tap_layers,
        verify_batches=verify_batches,
    )
    if target == "portable-ir-v2":
        return ir
    return link_stage_image(ir, target=target, compile_spirv=compile_spirv)
