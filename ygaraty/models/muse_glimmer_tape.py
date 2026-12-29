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

from ygaraty.checkpoints.safetensors_index import read_safetensors_dir
from ygaraty.compiler.graph.shapes import ShapeTape
from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir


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



def build_muse_glimmer_tape(
    manifest: Mapping[str, Any],
    first: int = 0,
    last: int | None = None,
    *,
    context: int | None = None,
) -> ShapeTape:
    """Build a ShapeTape describing a Muse-Glimmer NVFP4 stage slice `[first, last)`."""
    cfg = manifest["config"]
    num_layers = int(cfg["layers"])
    last = num_layers if last is None else int(last)
    if not 0 <= first < last <= num_layers:
        raise ValueError(f"Invalid layer range [{first}, {last}) for {num_layers} layers")

    ctx = int(context if context is not None else cfg.get("context", 8192))
    hidden = int(cfg["hidden"])
    intermediate = int(cfg["intermediate"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab"])
    sliding = cfg["sliding"]
    window = int(cfg["window"])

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
            "nvfp4_embed",
            [cur],
            (1, hidden),
            {"hidden": hidden, "vocab": vocab},
            name="embed",
        )
    for layer in range(first, last):
        kv_cap = min(ctx, window) if sliding[layer] else ctx
        kv_state = tape.declare_state(
            f"kv_cache_{layer}",
            (kv_cap, kv_heads * head_dim * 2),
        )
        h = tape.op(
            "rms_norm", [cur], (1, hidden), {"layer": layer, "role": "input_ln"},
            name=f"l{layer}_in_ln",
        )
        q = tape.op(
            "nvfp4_matmul", [h], (1, int(cfg["heads"]) * head_dim),
            {"layer": layer, "role": "q_proj"}, name=f"l{layer}_q",
        )
        k = tape.op(
            "nvfp4_matmul", [h], (1, kv_heads * head_dim),
            {"layer": layer, "role": "k_proj"}, name=f"l{layer}_k",
        )
        v = tape.op(
            "nvfp4_matmul", [h], (1, kv_heads * head_dim),
            {"layer": layer, "role": "v_proj"}, name=f"l{layer}_v",
        )
        g = tape.op(
            "nvfp4_matmul", [h], (1, int(cfg["heads"]) * head_dim),
            {"layer": layer, "role": "gate_proj"}, name=f"l{layer}_agate",
        )
        attn = tape.op(
            "gated_attn",
            [q, k, v, g, kv_state],
            (1, int(cfg["heads"]) * head_dim),
            {
                "layer": layer,
                "sliding": bool(sliding[layer]),
                "window": window,
                "rope_theta": float(cfg["layer_rope_theta"][layer]),
            },
            name=f"l{layer}_attn",
        )
        o = tape.op(
            "nvfp4_matmul", [attn], (1, hidden),
            {"layer": layer, "role": "o_proj"}, name=f"l{layer}_o",
        )
        o = tape.op(
            "rms_norm", [o], (1, hidden), {"layer": layer, "role": "post_attn_ln"},
            name=f"l{layer}_post_attn_ln",
        )
        cur = tape.op(
            "residual_add", [cur, o], (1, hidden), {"layer": layer},
            name=f"l{layer}_res1",
        )
        f_in = tape.op(
            "rms_norm", [cur], (1, hidden), {"layer": layer, "role": "pre_ffn_ln"},
            name=f"l{layer}_pre_ffn_ln",
        )
        f_gate = tape.op(
            "nvfp4_matmul", [f_in], (1, intermediate),
            {"layer": layer, "role": "ffn_gate"}, name=f"l{layer}_ffn_gate",
        )
        f_up = tape.op(
            "nvfp4_matmul", [f_in], (1, intermediate),
            {"layer": layer, "role": "ffn_up"}, name=f"l{layer}_ffn_up",
        )
        f_act = tape.op(
            "swiglu", [f_gate, f_up], (1, intermediate), {"layer": layer},
            name=f"l{layer}_swiglu",
        )
        f_down = tape.op(
            "nvfp4_matmul", [f_act], (1, hidden),
            {"layer": layer, "role": "ffn_down"}, name=f"l{layer}_ffn_down",
        )
        f_down = tape.op(
            "rms_norm", [f_down], (1, hidden), {"layer": layer, "role": "post_ffn_ln"},
            name=f"l{layer}_post_ffn_ln",
        )
        cur = tape.op(
            "residual_add", [cur, f_down], (1, hidden), {"layer": layer},
            name=f"l{layer}_res2",
        )
    if last == num_layers:
        cur = tape.op(
            "nvfp4_head",
            [cur],
            (1, vocab),
            {"hidden": hidden, "vocab": vocab},
            name="lm_head",
        )
        cur = tape.op(
            "logit_softcap",
            [cur],
            (1, vocab),
            {"cap": float(cfg.get("final_logit_softcapping", 20.0))},
            name="softcap",
        )
        tape.op("sample", [cur], (1, 1), {"vocab": vocab}, name="sample")
    return tape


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
    """Build a Muse-Glimmer ShapeTape and lower it via the unified StageImageV2 compiler."""
    num_layers = int(manifest["config"]["layers"])
    last_i = num_layers if last is None else int(last)
    tape = build_muse_glimmer_tape(manifest, first=first, last=last_i, context=context)
    return lower_tape_to_stage_ir(
        tape,
        manifest,
        first=first,
        last=last_i,
        context=context,
        admission=admission,
        batch_sizes=batch_sizes,
        use_sg_gemm=use_sg_gemm,
        use_tensor_gemm=use_tensor_gemm,
        dflash_tap_layers=dflash_tap_layers,
        verify_batches=verify_batches,
    )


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
