"""Tests for sharded safetensors NVFP4 loading, StageImageV2 compilation,
planner profiling, and live Metal GPU-vs-CPU parity for Muse-Glimmer-1.5-NVFP4.
"""

from __future__ import annotations

import ctypes
import json
import math
import platform
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from ygaraty.backends.webgpu.catalog import catalog
from ygaraty.backends.webgpu.checkpoints.safetensors_index import (
    FP4_E2M1_LUT,
    FP8_E4M3FN_LUT,
    dequantize_mxfp8_numpy,
    dequantize_nvfp4_numpy,
    is_safetensors_checkpoint,
    quantize_mxfp8_numpy,
    quantize_nvfp4_numpy,
    read_safetensors_dir,
    write_safetensors_file,
)
from ygaraty.compiler.gguf_planner import (
    WorkerProfile,
    extract_gguf_profile,
    plan_distributed_stages,
)
from ygaraty.compiler.stage_ir import validate_stage_image
from ygaraty.models.muse_glimmer_tape import (
    compile_muse_glimmer_stage,
    inspect_muse_glimmer_safetensors,
    lower_muse_glimmer_to_stage_ir,
)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _rms_norm_np(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    y = x * inv
    if weight is not None:
        y = y * (1.0 + weight)
    return y.astype(np.float32)


def _apply_neox_rope_np(x: np.ndarray, pos: int, theta: float) -> np.ndarray:
    # x: [..., head_dim]
    hd = x.shape[-1]
    half = hd // 2
    idx = np.arange(half, dtype=np.float32)
    freqs = theta ** (-2.0 * idx / float(hd))
    ang = float(pos) * freqs
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    x0 = x[..., :half]
    x1 = x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1).astype(np.float32)


def _make_mini_muse_checkpoint(
    root: Path,
    *,
    layers: int = 4,
    hidden: int = 256,
    intermediate: int = 512,
    heads: int = 2,
    kv_heads: int = 1,
    head_dim: int = 128,
    vocab: int = 64,
    window: int = 3,
    seed: int = 42,
) -> tuple[Path, dict[str, Any]]:
    """Create a 2-shard synthetic NVFP4 Muse-Glimmer-1.5 checkpoint and return CPU weights."""
    rng = np.random.default_rng(seed)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    layer_types = ["sliding_attention" if (i % 4) != 3 else "full_attention" for i in range(layers)]
    layer_rope_theta = [500000.0 if lt == "sliding_attention" else 0.0 for lt in layer_types]

    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": 200092,
        "video_token_id": 200091,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "sliding_window": window,
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        },
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    shard1: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    shard2: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    cpu_weights: dict[str, np.ndarray] = {}

    def _add_nvfp4(target: dict, prefix: str, rows: int, cols: int, scale: float = 0.08):
        w_f32 = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        w_u8, s_u8, s2 = quantize_nvfp4_numpy(w_f32)
        target[f"{prefix}.weight"] = ("U8", w_u8.shape, w_u8.tobytes())
        target[f"{prefix}.weight_scale"] = ("F8_E4M3", s_u8.shape, s_u8.tobytes())
        target[f"{prefix}.weight_scale_2"] = ("F32", s2.shape, s2.tobytes())
        cpu_weights[prefix] = dequantize_nvfp4_numpy(w_u8, s_u8, s2)

    def _add_bf16_norm(target: dict, name: str, size: int):
        w = (rng.standard_normal(size) * 0.1).astype(np.float32)
        bf16 = _f32_to_bf16_u16(w)
        target[name] = ("BF16", (size,), bf16.tobytes())
        cpu_weights[name] = _bf16_u16_to_f32(bf16)

    _add_nvfp4(shard1, "model.language_model.embed_tokens", vocab, hidden, scale=0.2)
    _add_nvfp4(shard2, "lm_head", vocab, hidden, scale=0.1)
    _add_bf16_norm(shard2, "model.language_model.norm.weight", hidden)

    for layer in range(layers):
        tgt = shard1 if layer < layers // 2 else shard2
        lp = f"model.language_model.layers.{layer}"
        _add_bf16_norm(tgt, f"{lp}.input_layernorm.weight", hidden)
        _add_bf16_norm(tgt, f"{lp}.post_attention_layernorm.weight", hidden)
        _add_bf16_norm(tgt, f"{lp}.pre_feedforward_layernorm.weight", hidden)
        _add_bf16_norm(tgt, f"{lp}.post_feedforward_layernorm.weight", hidden)

        _add_nvfp4(tgt, f"{lp}.self_attn.q_proj", q_dim, hidden)
        _add_nvfp4(tgt, f"{lp}.self_attn.k_proj", kv_dim, hidden)
        _add_nvfp4(tgt, f"{lp}.self_attn.v_proj", kv_dim, hidden)
        _add_nvfp4(tgt, f"{lp}.self_attn.gate_proj", q_dim, hidden)
        _add_nvfp4(tgt, f"{lp}.self_attn.o_proj", hidden, q_dim)

        _add_nvfp4(tgt, f"{lp}.mlp.gate_proj", intermediate, hidden)
        _add_nvfp4(tgt, f"{lp}.mlp.up_proj", intermediate, hidden)
        _add_nvfp4(tgt, f"{lp}.mlp.down_proj", hidden, intermediate)

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    write_safetensors_file(root / s1_name, shard1)
    write_safetensors_file(root / s2_name, shard2)
    weight_map = {k: s1_name for k in shard1}
    weight_map.update({k: s2_name for k in shard2})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root, cpu_weights


def _muse_forward_numpy(
    token_ids: list[int],
    cfg: dict[str, Any],
    w: dict[str, np.ndarray],
) -> np.ndarray:
    """Exact NumPy CPU reference for Muse-Glimmer-1.5 decode sequence (returns final logits)."""
    layers = int(cfg["layers"])
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    window = int(cfg["window"])
    sliding = cfg["sliding"]
    thetas = cfg["layer_rope_theta"]
    rms_eps = float(cfg["rms_norm_eps"])
    post_eps = float(cfg["post_norm_eps"])
    qk_scale = float(cfg["qk_scale_factor"]) / math.sqrt(float(head_dim))
    out_mul = float(cfg["output_multiplier"])
    softcap = float(cfg["final_logit_softcapping"])
    gqa = heads // kv_heads

    k_caches = [[] for _ in range(layers)]
    v_caches = [[] for _ in range(layers)]
    last_logits = None

    for pos, tok in enumerate(token_ids):
        x = _rms_norm_np(w["model.language_model.embed_tokens"][tok].copy(), None, rms_eps)
        for layer in range(layers):
            lp = f"model.language_model.layers.{layer}"
            h = _rms_norm_np(x, w[f"{lp}.input_layernorm.weight"], rms_eps)
            q = (w[f"{lp}.self_attn.q_proj"] @ h).reshape(heads, head_dim)
            k = (w[f"{lp}.self_attn.k_proj"] @ h).reshape(kv_heads, head_dim)
            v = (w[f"{lp}.self_attn.v_proj"] @ h).reshape(kv_heads, head_dim)
            gate = (w[f"{lp}.self_attn.gate_proj"] @ h).reshape(heads, head_dim)

            q = _rms_norm_np(q, None, rms_eps)
            k = _rms_norm_np(k, None, rms_eps)
            if float(thetas[layer]) > 0.0:
                q = _apply_neox_rope_np(q, pos, float(thetas[layer]))
                k = _apply_neox_rope_np(k, pos, float(thetas[layer]))
            q = q * qk_scale

            # Quantize KV cache to FP16 to match GPU FP16 KV cache
            k_caches[layer].append(k.astype(np.float16).astype(np.float32))
            v_caches[layer].append(v.astype(np.float16).astype(np.float32))

            start = max(0, pos + 1 - window) if sliding[layer] else 0
            attn_out = np.zeros((heads, head_dim), dtype=np.float32)
            for head in range(heads):
                kvh = head // gqa
                ks = np.stack([k_caches[layer][p][kvh] for p in range(start, pos + 1)], axis=0)
                vs = np.stack([v_caches[layer][p][kvh] for p in range(start, pos + 1)], axis=0)
                scores = ks @ q[head]
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs = probs / np.sum(probs)
                attn_out[head] = probs @ vs

            sig_gate = 1.0 / (1.0 + np.exp(-gate))
            attn_gated = (attn_out * sig_gate).reshape(-1)
            o = w[f"{lp}.self_attn.o_proj"] @ attn_gated
            x = x + _rms_norm_np(o, w[f"{lp}.post_attention_layernorm.weight"], post_eps)

            h = _rms_norm_np(x, w[f"{lp}.pre_feedforward_layernorm.weight"], rms_eps)
            mg = w[f"{lp}.mlp.gate_proj"] @ h
            mu = w[f"{lp}.mlp.up_proj"] @ h
            act = (mg / (1.0 + np.exp(-mg))) * mu
            down = w[f"{lp}.mlp.down_proj"] @ act
            x = x + _rms_norm_np(down, w[f"{lp}.post_feedforward_layernorm.weight"], post_eps)

        h_final = _rms_norm_np(x, w["model.language_model.norm.weight"], rms_eps)
        logits = (w["lm_head"] @ h_final) * out_mul
        if softcap > 0.0:
            logits = softcap * np.tanh(logits / softcap)
        last_logits = logits.astype(np.float32)

    assert last_logits is not None
    return last_logits


class TestMuseGlimmerNVFP4(unittest.TestCase):
    def test_nvfp4_quant_dequant_roundtrip(self) -> None:
        self.assertEqual(len(FP4_E2M1_LUT), 16)
        self.assertEqual(len(FP8_E4M3FN_LUT), 256)
        self.assertAlmostEqual(float(FP8_E4M3FN_LUT[126]), 448.0, places=5)
        self.assertTrue(np.isnan(FP8_E4M3FN_LUT[127]))

        rng = np.random.default_rng(7)
        w = (rng.standard_normal((32, 128)) * 0.25).astype(np.float32)
        w_u8, s_u8, s2 = quantize_nvfp4_numpy(w)
        self.assertEqual(w_u8.shape, (32, 64))
        self.assertEqual(s_u8.shape, (32, 8))
        self.assertEqual(s2.shape, (1,))

        w_rec = dequantize_nvfp4_numpy(w_u8, s_u8, s2)
        cos = float(np.dot(w.ravel(), w_rec.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_rec)))
        self.assertGreater(cos, 0.99)

    def test_mxfp8_quant_dequant_and_metal_parity(self) -> None:
        rng = np.random.default_rng(13)
        rows, cols, seq = 64, 128, 4
        w = (rng.standard_normal((rows, cols)) * 0.4).astype(np.float32)
        x = (rng.standard_normal((seq, cols)) * 0.5).astype(np.float32)
        bias_f32 = (rng.standard_normal(rows) * 0.1).astype(np.float32)
        bias_bf16 = _f32_to_bf16_u16(bias_f32)
        bias_ref = _bf16_u16_to_f32(bias_bf16)

        w_u8, s_e8m0 = quantize_mxfp8_numpy(w)
        w_rec = dequantize_mxfp8_numpy(w_u8, s_e8m0)
        cos = float(np.dot(w.ravel(), w_rec.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_rec)))
        self.assertGreater(cos, 0.999)

        if platform.system() != "Darwin":
            return
        from ygaraty.compiler.kernel_registry import METAL_PACKED_DIR
        from ygaraty.backends.native.native_build import load_packed_metal_lib

        lib = load_packed_metal_lib()
        gpu = lib.yg_open()
        if not gpu:
            return
        try:
            src = (METAL_PACKED_DIR / "muse_vision_mxfp8.metal").read_bytes()
            null_u32 = ctypes.POINTER(ctypes.c_uint32)()
            threads = (ctypes.c_uint32 * 3)(128, 1, 1)
            pid = int(lib.metal_pipeline(gpu, src, b"muse_mxfp8_gemm", threads, null_u32, 0, null_u32, 0))
            self.assertTrue(pid)

            bw = int(lib.yg_buffer(gpu, w_u8.nbytes, 140))
            bs = int(lib.yg_buffer(gpu, s_e8m0.nbytes, 140))
            bb = int(lib.yg_buffer(gpu, bias_bf16.nbytes, 140))
            bx = int(lib.yg_buffer(gpu, x.nbytes, 140))
            by = int(lib.yg_buffer(gpu, seq * rows * 4, 140))
            lib.yg_write(gpu, bw, 0, w_u8.tobytes(), w_u8.nbytes)
            lib.yg_write(gpu, bs, 0, s_e8m0.tobytes(), s_e8m0.nbytes)
            lib.yg_write(gpu, bb, 0, bias_bf16.tobytes(), bias_bf16.nbytes)
            lib.yg_write(gpu, bx, 0, x.tobytes(), x.nbytes)
            lib.yg_wait(gpu)

            entries = (ctypes.c_uint32 * 15)(
                bw, 0, w_u8.nbytes,
                bs, 0, s_e8m0.nbytes,
                bb, 0, bias_bf16.nbytes,
                bx, 0, x.nbytes,
                by, 0, seq * rows * 4,
            )
            bid = int(lib.yg_bind(gpu, pid, entries, 5))
            cmds = np.asarray(
                [[4, 0, rows, cols, seq, 1], [0, bid, rows // 4, seq, 1, 0]],
                dtype=np.uint32,
            )
            gpu_ms = ctypes.c_double(0.0)
            self.assertTrue(
                lib.yg_execute(gpu, cmds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), 2, 0, ctypes.byref(gpu_ms))
            )
            self.assertTrue(lib.yg_wait(gpu))
            y_gpu = np.empty((seq, rows), dtype=np.float32)
            lib.yg_map(gpu, by, y_gpu.ctypes.data_as(ctypes.c_void_p), y_gpu.nbytes)
            y_ref = x @ w_rec.T + bias_ref[None, :]
            max_diff = float(np.max(np.abs(y_gpu - y_ref)))
            self.assertLess(max_diff, 1e-4)
        finally:
            lib.yg_close(gpu)

    def test_sharded_safetensors_compile_and_planner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = _make_mini_muse_checkpoint(Path(tmp))
            self.assertTrue(is_safetensors_checkpoint(root))
            ckpt = read_safetensors_dir(root)
            self.assertEqual(len(ckpt.paths), 2)
            self.assertIn("lm_head.weight", ckpt.tensors)
            self.assertIn("model.language_model.layers.3.self_attn.gate_proj.weight", ckpt.tensors)

            manifest = inspect_muse_glimmer_safetensors(root, context=32)
            self.assertEqual(manifest["config"]["family"], "muse_glimmer")
            self.assertEqual(manifest["config"]["sliding"], [True, True, True, False])
            self.assertEqual(manifest["config"]["layer_rope_theta"], [500000.0, 500000.0, 500000.0, 0.0])

            # Planner profile handles sharded safetensors & 3:1 sliding window KV
            profile = extract_gguf_profile(manifest, context=32)
            self.assertEqual(profile.family, "muse_glimmer")
            self.assertEqual(len(profile.layers), 4)
            self.assertGreater(profile.embed_bytes, 0)
            self.assertGreater(profile.head_bytes, 0)
            # Sliding layers (window=3) have smaller KV than global layer (ctx=32)
            self.assertLess(profile.layers[0].kv_per_slot_bytes, profile.layers[3].kv_per_slot_bytes)

            plan = plan_distributed_stages(
                profile,
                [
                    WorkerProfile(name="m5", memory_budget_bytes=20 << 30, bandwidth_gb_s=150.0),
                    WorkerProfile(name="m1", memory_budget_bytes=12 << 30, bandwidth_gb_s=68.0),
                ],
            )
            self.assertTrue(all(s.fits_memory for s in plan.stages))
            self.assertEqual(plan.stages[0].first, 0)
            self.assertEqual(plan.stages[-1].last, 4)

            # Portable IR + Metal linked single-stage & 2-stage splits
            ir = lower_muse_glimmer_to_stage_ir(manifest, first=0, last=4, context=32)
            validate_stage_image(ir)
            self.assertIn("prefillBatches", ir)
            self.assertTrue(any("safetensors" in b for b in ir["buffers"]))

            st0 = compile_muse_glimmer_stage(manifest, 0, 2, target="metal", context=32)
            st1 = compile_muse_glimmer_stage(manifest, 2, 4, target="metal", context=32)
            validate_stage_image(st0)
            validate_stage_image(st1)
            self.assertEqual(st0["target"], "metal-ir-v2")
            self.assertEqual(st1["target"], "metal-ir-v2")

    def test_catalog_contains_muse_glimmer_nvfp4(self) -> None:
        rows = {r["model"]: r for r in catalog()}
        self.assertIn("muse-glimmer-1.5-30b-nvfp4", rows)
        row = rows["muse-glimmer-1.5-30b-nvfp4"]
        self.assertEqual(row["family"], "muse_glimmer")
        self.assertEqual(row["hf_quant"], "NVFP4")
        self.assertEqual(row["layers"], 52)

    @unittest.skipUnless(platform.system() == "Darwin", "Metal GPU parity test requires macOS")
    def test_live_metal_gpu_parity_end_to_end(self) -> None:
        """Compile Muse-Glimmer Metal kernels and verify 4-layer decode logits match CPU."""
        from ygaraty.backends.native.native_build import load_packed_metal_lib

        lib = load_packed_metal_lib()
        gpu = lib.yg_open()
        if not gpu:
            self.skipTest("No Metal GPU available")

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root, cpu_w = _make_mini_muse_checkpoint(Path(tmp), window=3)
                manifest = inspect_muse_glimmer_safetensors(root, context=16)
                img = compile_muse_glimmer_stage(
                    manifest, 0, 4, target="metal", context=16, batch_sizes=()
                )
                validate_stage_image(img)

                # Load all buffers onto Metal GPU directly from sharded safetensors slices
                gpu_bufs: list[int] = []
                for b in img["buffers"]:
                    size = int(b["size"])
                    handle = lib.yg_buffer(gpu, size, int(b["usage"]))
                    self.assertTrue(handle, f"yg_buffer failed for {b['id']}")
                    gpu_bufs.append(handle)
                    st = b.get("safetensors")
                    if st:
                        shard_file = root / st["path"]
                        with shard_file.open("rb") as f:
                            f.seek(int(st["offset"]))
                            raw = f.read(int(st["length"]))
                        self.assertEqual(len(raw), int(st["length"]))
                        ok = lib.yg_write(gpu, handle, 0, raw, len(raw))
                        self.assertTrue(ok)
                self.assertTrue(lib.yg_wait(gpu))

                # Compile all Metal shaders
                from ygaraty.compiler.kernel_registry import METAL_PACKED_DIR, NATIVE_DIR

                null_u32 = ctypes.POINTER(ctypes.c_uint32)()
                src_cache: dict[str, bytes] = {}
                pipelines: list[int] = []
                for s in img["shaders"]:
                    if s["entry"] in ("argmax_vocab", "sample_top_k_top_p"):
                        pipelines.append(0)
                        continue
                    sf = str(s["sourceFile"])
                    if sf not in src_cache:
                        p = Path(sf)
                        if not p.is_file():
                            p = METAL_PACKED_DIR / sf
                        if not p.is_file():
                            p = NATIVE_DIR / sf
                        src_cache[sf] = p.read_bytes()
                    src = src_cache[sf]
                    entry = s["entry"].encode("utf-8")
                    tg = s.get("threads") or [128, 1, 1]
                    threads = (ctypes.c_uint32 * 3)(int(tg[0]), int(tg[1]), int(tg[2]))
                    pid = int(lib.metal_pipeline(gpu, src, entry, threads, null_u32, 0, null_u32, 0))
                    self.assertTrue(pid, f"metal_pipeline failed for {entry}")
                    pipelines.append(pid)

                # Create bindings
                bindings: list[int] = []
                for shader_id, entries in img["bindings"]:
                    if not pipelines[shader_id]:
                        bindings.append(0)
                        continue
                    flat: list[int] = []
                    for j in range(0, len(entries), 3):
                        flat.append(gpu_bufs[entries[j]])
                        flat.append(int(entries[j + 1]))
                        flat.append(int(entries[j + 2]))
                    arr = (ctypes.c_uint32 * len(flat))(*flat)
                    b_id = int(lib.yg_bind(gpu, pipelines[shader_id], arr, len(entries) // 3))
                    self.assertTrue(b_id)
                    bindings.append(b_id)

                # Run 5 decode steps (exceeding sliding window=3 to verify ring-buffer wrap!)
                token_seq = [5, 17, 3, 42, 11]
                ids_buf = gpu_bufs[img["input"]]
                logits_buf = gpu_bufs[img["logits"]]
                vocab = int(manifest["config"]["vocab"])
                decode_batch = img["programs"][0][0]
                YG_CMD_DISPATCH = 0
                YG_CMD_PUSH_4 = 4

                for pos, tok in enumerate(token_seq):
                    tok_bytes = struct.pack("<I", tok)
                    self.assertTrue(lib.yg_write(gpu, ids_buf, 0, tok_bytes, 4))
                    cmds: list[list[int]] = []
                    for op in decode_batch["commands"]:
                        if isinstance(op, dict) and op.get("op") == "sample":
                            continue
                        push = list(op.get("push") or ())
                        for pp in op.get("pushPatches") or ():
                            if pp["var"] == "position":
                                push[int(pp["word"])] = pos
                        if push:
                            padded = push + [0] * ((4 - len(push) % 4) % 4)
                            for off in range(0, len(padded), 4):
                                cmds.append([
                                    YG_CMD_PUSH_4,
                                    off,
                                    int(padded[off]) & 0xFFFFFFFF,
                                    int(padded[off + 1]) & 0xFFFFFFFF,
                                    int(padded[off + 2]) & 0xFFFFFFFF,
                                    int(padded[off + 3]) & 0xFFFFFFFF,
                                ])
                        gx, gy, gz = op["grid"]
                        cmds.append([
                            YG_CMD_DISPATCH,
                            bindings[int(op["binding"])],
                            int(gx),
                            int(gy),
                            int(gz),
                            0,
                        ])
                    cmd_arr = np.asarray(cmds, dtype=np.uint32)
                    gpu_ms = ctypes.c_double(0.0)
                    ok = lib.yg_execute(
                        gpu,
                        cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        len(cmds),
                        0,
                        ctypes.byref(gpu_ms),
                    )
                    self.assertTrue(ok)
                    self.assertTrue(lib.yg_wait(gpu))

                out_arr = np.empty(vocab, dtype=np.float32)
                ok = lib.yg_map(
                    gpu, logits_buf, out_arr.ctypes.data_as(ctypes.c_void_p), out_arr.nbytes
                )
                self.assertTrue(ok)

                ref_logits = _muse_forward_numpy(token_seq, manifest["config"], cpu_w)
                max_diff = float(np.max(np.abs(out_arr - ref_logits)))
                cos = float(
                    np.dot(out_arr, ref_logits)
                    / (np.linalg.norm(out_arr) * np.linalg.norm(ref_logits))
                )
                self.assertGreater(cos, 0.99999, f"cos={cos}, max_diff={max_diff}")
                self.assertLess(max_diff, 1e-3, f"max_diff={max_diff}, cos={cos}")
        finally:
            lib.yg_close(gpu)

    def test_official_chat_ui_and_streaming_endpoints(self) -> None:
        """Verify MuseSession + muse_http_handler serve Ygaraty's official /chat UI and SSE streaming."""
        import http.client
        import struct
        import threading
        from http.server import ThreadingHTTPServer
        from types import SimpleNamespace
        from ygaraty.backends.native.muse_launch import MuseSession, muse_http_handler

        class FakeTokenizer:
            def token_to_id(self, s: str) -> int | None:
                return 200001 if s == "<|eot|>" else None

            def encode(self, text: str, add_special_tokens: bool = False) -> Any:
                return SimpleNamespace(ids=[1, 2, 3])

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                words = {10: "Hello", 11: " Muse", 12: "!"}
                return "".join(words.get(i, "") for i in ids)

        class FakeEngine:
            adapter = "Apple M5"
            backend = "metal"
            first = 0
            last = 52
            loaded_bytes = 15_670_000_000

            def __init__(self) -> None:
                self._seq = iter([10, 11, 12, 200001])

            def reset(self) -> None:
                self._seq = iter([10, 11, 12, 200001])

            def step(self, pos: int, payload: bytes, *, seq_len: int = 1, include_head: bool = True, **_kw: Any):
                if not include_head:
                    return b"", 0.1
                return struct.pack("<I", next(self._seq)), 0.1

            def close(self) -> None:
                pass

        session = MuseSession(
            FakeEngine(),
            FakeTokenizer(),
            api_key="test-secret",
            no_auth=False,
            context=8192,
            use_tensor_gemm=True,
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), muse_http_handler(session))
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            # 1. Official chat HTML + JS assets load without auth
            conn.request("GET", "/chat")
            r = conn.getresponse()
            body = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn("public_chat.mjs", body)

            conn.request("GET", "/public_chat.mjs")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            r.read()

            # 2. Auth is enforced on /v1/models when no_auth=False
            conn.request("GET", "/v1/models")
            r = conn.getresponse()
            self.assertEqual(r.status, 401)
            r.read()

            hdrs = {"Authorization": "Bearer test-secret"}
            conn.request("GET", "/v1/models", headers=hdrs)
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            models = json.loads(r.read())
            self.assertEqual(models["data"][0]["id"], "muse-glimmer-1.5-30b-nvfp4")

            conn.request("GET", "/v1/status", headers=hdrs)
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            st = json.loads(r.read())
            self.assertEqual(st["context_tokens"], 8192)
            self.assertEqual(st["workers"][0]["adapter"], "Apple M5")

            # 3. Streaming SSE chat completions
            payload = json.dumps({
                "model": "muse-glimmer-1.5-30b-nvfp4",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 16,
            })
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=payload,
                headers={**hdrs, "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertIn("text/event-stream", r.getheader("Content-Type", ""))
            raw_sse = r.read().decode("utf-8")
            self.assertIn("data: [DONE]", raw_sse)
            chunks = []
            for line in raw_sse.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    ev = json.loads(line[6:])
                    if ev["choices"] and "content" in ev["choices"][0]["delta"]:
                        chunks.append(ev["choices"][0]["delta"]["content"])
            self.assertEqual("".join(chunks), "Hello Muse!")
            conn.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_repetition_loop_guard(self) -> None:
        from ygaraty.backends.native.muse_dflash2 import _has_repetition_loop

        # Normal varied token sequence does not trigger
        normal = list(range(100, 220))
        self.assertFalse(_has_repetition_loop(normal))

        # 2-3 normal repetitions of a short statement do not trigger
        stmt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        self.assertFalse(_has_repetition_loop(normal + stmt * 3))

        # 6 verbatim repetitions of a 10-token printf line triggers cleanly
        self.assertTrue(_has_repetition_loop(normal + stmt * 6))

        # Single-token stutter (32x) triggers cleanly
        self.assertTrue(_has_repetition_loop(normal + [42] * 32))


if __name__ == "__main__":
    unittest.main()
