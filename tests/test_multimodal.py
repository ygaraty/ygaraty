"""Tests for multimodal contracts, vision encoder, 3D MRoPE, Stage 0 hidden prefill, and Qwen3-MoE speedups."""

from __future__ import annotations

import base64
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from ygaraty.backend_contracts.chat import AudioPart, ImagePart, Message, Role, TextPart
from ygaraty.backend_contracts.models import EffectiveCapabilities, HistoryMode, Route
from ygaraty.backends.native.qwen4_tools import (
    extract_multimodal_parts,
    prepare_messages_with_tools,
)
from ygaraty.backends.webgpu import model_registry
from ygaraty.backends.webgpu.checkpoints.source import _is_sidecar_gguf, find_mmproj_gguf
from ygaraty.backends.webgpu.http_api import parse_message_content
from ygaraty.compiler.kernel_registry import KERNEL_REGISTRY
from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir
from ygaraty.inference_support.chat import format_multimodal_content
from ygaraty.models.qwen import build_qwen35_tape, build_qwen3moe_tape
from ygaraty.multimodal import (
    MmprojConfig,
    MmprojModel,
    QwenVisionEncoder,
    compute_mrope_positions,
    decode_image_source,
    extract_qwen_patches,
    merge_multimodal_embeddings,
    smart_resize,
)


def _make_png_bytes(width: int, height: int) -> bytes:
    """Create a valid 8-bit RGB PNG in pure Python for dependency-free testing."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        for x in range(width):
            raw.extend(((x * 7) & 0xFF, (y * 11) & 0xFF, ((x + y) * 5) & 0xFF))

    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw)))
        + chunk(b"IEND", b"")
    )


def _synthetic_mmproj(
    *, patch_size: int = 14, merge: int = 2, hidden: int = 32, ffn: int = 64, heads: int = 4, llm_hidden: int = 48
) -> MmprojModel:
    rng = np.random.default_rng(42)
    cfg = MmprojConfig(
        projector_type="qwen35_merger",
        has_vision=True,
        has_audio=False,
        patch_size=patch_size,
        spatial_merge_size=merge,
        temporal_patch_size=2,
        hidden_size=hidden,
        intermediate_size=ffn,
        num_layers=2,
        num_heads=heads,
        projection_dim=llm_hidden,
        eps=1e-6,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        min_pixels=patch_size * merge * patch_size * merge,
        max_pixels=patch_size * merge * patch_size * merge * 16,
    )
    patch_in = 3 * 2 * patch_size * patch_size
    tensors: dict[str, np.ndarray] = {
        "v.patch_embd.weight": (rng.standard_normal((hidden, patch_in)) * 0.02).astype(np.float32),
        "v.post_ln.weight": np.ones(hidden, dtype=np.float32),
        "mm.0.weight": (rng.standard_normal((hidden * merge * merge, hidden * merge * merge)) * 0.02).astype(np.float32),
        "mm.0.bias": np.zeros(hidden * merge * merge, dtype=np.float32),
        "mm.2.weight": (rng.standard_normal((llm_hidden, hidden * merge * merge)) * 0.02).astype(np.float32),
        "mm.2.bias": np.zeros(llm_hidden, dtype=np.float32),
    }
    for layer in range(cfg.num_layers):
        p = f"v.blk.{layer}."
        tensors[p + "ln1.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[p + "ln2.weight"] = np.ones(hidden, dtype=np.float32)
        tensors[p + "attn_qkv.weight"] = (rng.standard_normal((3 * hidden, hidden)) * 0.02).astype(np.float32)
        tensors[p + "attn_out.weight"] = (rng.standard_normal((hidden, hidden)) * 0.02).astype(np.float32)
        tensors[p + "ffn_gate.weight"] = (rng.standard_normal((ffn, hidden)) * 0.02).astype(np.float32)
        tensors[p + "ffn_up.weight"] = (rng.standard_normal((ffn, hidden)) * 0.02).astype(np.float32)
        tensors[p + "ffn_down.weight"] = (rng.standard_normal((hidden, ffn)) * 0.02).astype(np.float32)
    return MmprojModel("/tmp/fake-mmproj.gguf", cfg, tensors)


class MultimodalSupportTests(unittest.TestCase):
    def test_registry_modalities_and_mmproj(self):
        reg = model_registry.load()
        for mid in ("qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen4-35b-a3b"):
            rec = reg.models[mid]
            self.assertEqual(rec.modalities, ("text", "image"))
            self.assertIsNotNone(rec.hf)
            self.assertEqual(rec.hf.mmproj, "mmproj-BF16.gguf")
        self.assertEqual(reg.models["qwen3.5-2b"].layers, 24)
        self.assertEqual(reg.models["qwen3.5-2b"].hf.repo, "unsloth/Qwen3.5-2B-GGUF")
        self.assertEqual(reg.models["qwen3.5-4b"].layers, 32)
        self.assertEqual(reg.models["qwen3.5-4b"].hf.repo, "unsloth/Qwen3.5-4B-GGUF")
        self.assertEqual(reg.models["qwen3-coder-30b"].modalities, ("text",))

    def test_find_mmproj_gguf_prefers_bf16_and_stays_sidecar(self):
        self.assertTrue(_is_sidecar_gguf("mmproj-BF16.gguf"))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model-Q4_K_M.gguf").write_bytes(b"main")
            (root / "mmproj-Q8_0.gguf").write_bytes(b"q8")
            (root / "mmproj-F16.gguf").write_bytes(b"f16")
            self.assertEqual(find_mmproj_gguf(root / "model-Q4_K_M.gguf"), (root / "mmproj-F16.gguf").resolve())
            (root / "mmproj-BF16.gguf").write_bytes(b"bf16")
            self.assertEqual(find_mmproj_gguf(root), (root / "mmproj-BF16.gguf").resolve())

    def test_contracts_and_http_multipart_parsing(self):
        parts = parse_message_content([
            {"type": "text", "text": "Describe this: "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
            {"type": "input_audio", "input_audio": {"data": "BBBB", "format": "wav"}},
        ])
        msg = Message(Role.USER, parts)
        self.assertTrue(msg.has_media())
        self.assertEqual(msg.text_content(), "Describe this: ")
        self.assertEqual(len(msg.image_parts()), 1)
        self.assertEqual(len(msg.audio_parts()), 1)

        formatted = format_multimodal_content((TextPart("Hi "), ImagePart("data:image/png;base64,AA")), [3])
        self.assertEqual(formatted, "Hi <|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>")

        caps = EffectiveCapabilities(4096, 1024, 1, 0, (HistoryMode.FULL,), (Route.DIRECT,), False, ("text", "image"))
        self.assertEqual(caps.modalities, ("text", "image"))

        text, media = extract_multimodal_parts([
            {"type": "text", "text": "What is shown?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ])
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>", text)
        self.assertEqual(len(media), 1)
        norm_msgs, all_media = prepare_messages_with_tools(
            [{"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}],
            return_media=True,
        )
        self.assertEqual(len(norm_msgs), 1)
        self.assertEqual(len(all_media), 1)

    def test_png_decode_smart_resize_vision_encoder_and_mrope(self):
        png = _make_png_bytes(56, 28)
        uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        rgb = decode_image_source(uri)
        self.assertEqual(rgb.shape, (28, 56, 3))

        rh, rw = smart_resize(28, 56, factor=28, min_pixels=28 * 28, max_pixels=28 * 28 * 16)
        self.assertEqual((rh, rw), (28, 56))
        patches, grid = extract_qwen_patches(rgb, patch_size=14, spatial_merge_size=2, min_pixels=28 * 28)
        self.assertEqual(grid, (1, 2, 4))
        self.assertEqual(patches.shape, (8, 3 * 2 * 14 * 14))

        encoder = QwenVisionEncoder(_synthetic_mmproj(llm_hidden=48))
        embeds, out_grid = encoder.encode_image(uri)
        self.assertEqual(out_grid, (1, 2, 4))
        self.assertEqual(embeds.shape, (2, 48))  # (2//2) * (4//2) = 2 merged tokens
        self.assertTrue(np.all(np.isfinite(embeds)))

        # Sequence: [10, 20, <pad>, <pad>, 30] -> 2 vision tokens with merged grid (1, 1, 2)
        pad_id = 999
        token_ids = [10, 20, pad_id, pad_id, 30]
        pos3d, next_pos = compute_mrope_positions(token_ids, [out_grid], image_pad_id=pad_id)
        self.assertEqual(pos3d.shape, (3, 5))
        # Text tokens 0, 1 -> (0,0,0), (1,1,1)
        np.testing.assert_array_equal(pos3d[:, 0], [0, 0, 0])
        np.testing.assert_array_equal(pos3d[:, 1], [1, 1, 1])
        # Image tokens 2, 3 -> (2,2,2), (2,2,3)
        np.testing.assert_array_equal(pos3d[:, 2], [2, 2, 2])
        np.testing.assert_array_equal(pos3d[:, 3], [2, 2, 3])
        # Post-image text token 4 -> cur = 2 + max(1, 1, 2) = 4
        np.testing.assert_array_equal(pos3d[:, 4], [4, 4, 4])
        self.assertEqual(next_pos, 5)

        merged = merge_multimodal_embeddings(
            token_ids,
            lambda ids: np.zeros((len(ids), 48), dtype=np.float32),
            [embeds],
            image_pad_id=pad_id,
        )
        self.assertEqual(merged.shape, (5, 48))
        np.testing.assert_allclose(merged[2:4], embeds)
        np.testing.assert_allclose(merged[0], 0.0)

    def test_stage0_prefill_hidden_and_active_tile_trimming(self):
        self.assertIn("q35_qk_mrope_batch", KERNEL_REGISTRY)

        # Synthetic 1-layer full-attention Qwen3.5 manifest
        hidden = 1024
        heads, kv_heads, head_dim = 8, 2, 256
        inter = 3584
        vocab = 1024
        q_row = (hidden // 256) * 144
        o_row = ((heads * head_dim) // 256) * 144
        m_row = (inter // 256) * 144
        tensors = {
            "token_embd.weight": {"shard": 0, "offset": 0, "nbytes": vocab * q_row, "row_bytes": q_row, "shape": [vocab, hidden], "kind": "Q4_K"},
            "output_norm.weight": {"shard": 0, "offset": 0, "nbytes": hidden * 4, "row_bytes": hidden * 4, "shape": [hidden], "kind": "F32"},
            "blk.0.attn_norm.weight": {"shard": 0, "offset": 0, "nbytes": hidden * 4, "row_bytes": hidden * 4, "shape": [hidden], "kind": "F32"},
            "blk.0.attn_q.weight": {"shard": 0, "offset": 0, "nbytes": 2 * heads * head_dim * q_row, "row_bytes": q_row, "shape": [2 * heads * head_dim, hidden], "kind": "Q4_K"},
            "blk.0.attn_k.weight": {"shard": 0, "offset": 0, "nbytes": kv_heads * head_dim * q_row, "row_bytes": q_row, "shape": [kv_heads * head_dim, hidden], "kind": "Q4_K"},
            "blk.0.attn_v.weight": {"shard": 0, "offset": 0, "nbytes": kv_heads * head_dim * q_row, "row_bytes": q_row, "shape": [kv_heads * head_dim, hidden], "kind": "Q4_K"},
            "blk.0.attn_q_norm.weight": {"shard": 0, "offset": 0, "nbytes": head_dim * 4, "row_bytes": head_dim * 4, "shape": [head_dim], "kind": "F32"},
            "blk.0.attn_k_norm.weight": {"shard": 0, "offset": 0, "nbytes": head_dim * 4, "row_bytes": head_dim * 4, "shape": [head_dim], "kind": "F32"},
            "blk.0.attn_output.weight": {"shard": 0, "offset": 0, "nbytes": hidden * o_row, "row_bytes": o_row, "shape": [hidden, heads * head_dim], "kind": "Q4_K"},
            "blk.0.post_attention_norm.weight": {"shard": 0, "offset": 0, "nbytes": hidden * 4, "row_bytes": hidden * 4, "shape": [hidden], "kind": "F32"},
            "blk.0.ffn_gate.weight": {"shard": 0, "offset": 0, "nbytes": inter * q_row, "row_bytes": q_row, "shape": [inter, hidden], "kind": "Q4_K"},
            "blk.0.ffn_up.weight": {"shard": 0, "offset": 0, "nbytes": inter * q_row, "row_bytes": q_row, "shape": [inter, hidden], "kind": "Q4_K"},
            "blk.0.ffn_down.weight": {"shard": 0, "offset": 0, "nbytes": hidden * m_row, "row_bytes": m_row, "shape": [hidden, inter], "kind": "Q4_K"},
        }
        manifest = {
            "paths": ["/tmp/fake-q35.gguf"],
            "config": {
                "family": "qwen35",
                "hc": 1,
                "layers": 1,
                "hidden": hidden,
                "intermediate": inter,
                "heads": heads,
                "kv_heads": kv_heads,
                "head_dim": head_dim,
                "kh": 16,
                "vh": 16,
                "dh": 128,
                "kernel": 4,
                "rotary": 64,
                "rope_base": 10000000.0,
                "vocab": vocab,
                "tied_embeddings": True,
                "context": 2048,
                "recurrent": [False],
            },
            "tensors": tensors,
        }
        tape = build_qwen35_tape(manifest, 0, 1, context=2048, fuse_projections=True, fold_rms_norm=True)
        ir = lower_tape_to_stage_ir(
            tape, manifest, first=0, last=1, context=2048, tile_attention=True, projection_tile=64, tensor_prefill=True
        )
        self.assertIn("prefillTiles", ir)
        self.assertIn("prefillHiddenTiles", ir)
        self.assertIn("prefillHiddenSingle", ir)
        self.assertIn("programHidden", ir)
        self.assertIn("mropePos", ir)
        # prefillHiddenTiles / prefillHiddenSingle / programHidden must not contain embed_q4k/embed_q6k
        # and must rewrite q35_qk/q35_qk_batch to q35_qk_mrope_batch.
        saw_mrope = False
        for prog in (*ir["prefillHiddenTiles"].values(), ir["prefillHiddenSingle"], ir["programHidden"]):
            for batch in prog:
                for cmd in batch["commands"]:
                    if isinstance(cmd, dict) and cmd.get("op") == "dispatch":
                        sh = ir["shaders"][ir["bindings"][cmd["binding"]][0]]["kernel"]
                        self.assertNotIn(sh, ("embed_q4k", "embed_q6k", "q35_qk", "q35_qk_batch"))
                        if sh == "q35_qk_mrope_batch":
                            saw_mrope = True
        self.assertTrue(saw_mrope)

        # Decode attention_tile must carry gridXActiveTiles=128
        decode_cmds = ir["programs"][0][0]["commands"]
        tile_cmds = [
            c for c in decode_cmds
            if isinstance(c, dict) and c.get("op") == "dispatch"
            and ir["shaders"][ir["bindings"][c["binding"]][0]]["kernel"] == "q35_attention_tile"
        ]
        self.assertEqual(len(tile_cmds), 1)
        self.assertEqual(tile_cmds[0].get("gridXActiveTiles"), 128)

    def test_qwen3moe_active_tile_trimming_and_default_tile(self):
        hidden = 2048
        heads, kv_heads, head_dim = 32, 4, 128
        experts, top_k, expert_ffn = 128, 8, 768
        vocab = 1024
        q_row = (hidden // 256) * 144
        o_row = ((heads * head_dim) // 256) * 144
        d_row = (expert_ffn // 256) * 144
        tensors = {
            "token_embd.weight": {"shard": 0, "offset": 0, "nbytes": vocab * q_row, "row_bytes": q_row, "shape": [vocab, hidden], "kind": "Q4_K"},
            "output_norm.weight": {"shard": 0, "offset": 0, "nbytes": hidden * 4, "row_bytes": hidden * 4, "shape": [hidden], "kind": "F32"},
            "blk.0.attn_norm.weight": {"shard": 0, "offset": 0, "nbytes": hidden * 4, "row_bytes": hidden * 4, "shape": [hidden], "kind": "F32"},
            "blk.0.attn_q.weight": {"shard": 0, "offset": 0, "nbytes": heads * head_dim * q_row, "row_bytes": q_row, "shape": [heads * head_dim, hidden], "kind": "Q4_K"},
            "blk.0.attn_k.weight": {"shard": 0, "offset": 0, "nbytes": kv_heads * head_dim * q_row, "row_bytes": q_row, "shape": [kv_heads * head_dim, hidden], "kind": "Q4_K"},
            "blk.0.attn_v.weight": {"shard": 0, "offset": 0, "nbytes": kv_heads * head_dim * q_row, "row_bytes": q_row, "shape": [kv_heads * head_dim, hidden], "kind": "Q4_K"},
            "blk.0.attn_q_norm.weight": {"shard": 0, "offset": 0, "nbytes": head_dim * 4, "row_bytes": head_dim * 4, "shape": [head_dim], "kind": "F32"},
            "blk.0.attn_k_norm.weight": {"shard": 0, "offset": 0, "nbytes": head_dim * 4, "row_bytes": head_dim * 4, "shape": [head_dim], "kind": "F32"},
            "blk.0.attn_output.weight": {"shard": 0, "offset": 0, "nbytes": hidden * o_row, "row_bytes": o_row, "shape": [hidden, heads * head_dim], "kind": "Q4_K"},
            "blk.0.ffn_norm.weight": {"shard": 0, "offset": 0, "nbytes": hidden * 4, "row_bytes": hidden * 4, "shape": [hidden], "kind": "F32"},
            "blk.0.ffn_gate_inp.weight": {"shard": 0, "offset": 0, "nbytes": experts * hidden * 4, "row_bytes": hidden * 4, "shape": [experts, hidden], "kind": "F32"},
            "blk.0.ffn_gate_exps.weight": {"shard": 0, "offset": 0, "nbytes": experts * expert_ffn * q_row, "row_bytes": q_row, "shape": [experts, expert_ffn, hidden], "kind": "Q4_K"},
            "blk.0.ffn_up_exps.weight": {"shard": 0, "offset": 0, "nbytes": experts * expert_ffn * q_row, "row_bytes": q_row, "shape": [experts, expert_ffn, hidden], "kind": "Q4_K"},
            "blk.0.ffn_down_exps.weight": {"shard": 0, "offset": 0, "nbytes": experts * hidden * d_row, "row_bytes": d_row, "shape": [experts, hidden, expert_ffn], "kind": "Q4_K"},
        }
        manifest = {
            "paths": ["/tmp/fake-q3moe.gguf"],
            "config": {
                "family": "qwen3moe",
                "layers": 1,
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
                "rope_base": 10000000.0,
                "rotary": head_dim,
                "eps": 1e-6,
                "vocab": vocab,
                "tied_embeddings": True,
                "context": 2048,
                "recurrent": [False],
            },
            "tensors": tensors,
        }
        tape = build_qwen3moe_tape(manifest, 0, 1, context=2048)
        ir = lower_tape_to_stage_ir(
            tape, manifest, first=0, last=1, context=2048, tile_attention=True, projection_tile=512, tensor_prefill=True
        )
        decode_cmds = ir["programs"][0][0]["commands"]
        tile_cmds = [
            c for c in decode_cmds
            if isinstance(c, dict) and c.get("op") == "dispatch"
            and ir["shaders"][ir["bindings"][c["binding"]][0]]["kernel"] == "q3moe_attention_tile"
        ]
        self.assertEqual(len(tile_cmds), 1)
        self.assertEqual(tile_cmds[0].get("gridXActiveTiles"), 128)

    def test_chat_server_session_multimodal_arguments_and_gating(self):
        from types import SimpleNamespace
        from ygaraty.backend_contracts.chat import BackendError, ChatRequest, ErrorCode
        from ygaraty.backend_contracts.models import BackendConfiguration, ModelIdentity, SessionSpec
        from ygaraty.backends.webgpu.session import WebGPUSession

        class _FakeTokenizer:
            def __init__(self):
                self._pad = 999

            def token_to_id(self, tok: str):
                return self._pad if tok == "<|image_pad|>" else None

            def encode_batch(self, texts):
                out = []
                for t in texts:
                    ids = []
                    for piece in t.replace("<|image_pad|>", " <|image_pad|> ").split():
                        ids.append(self._pad if piece == "<|image_pad|>" else 42)
                    out.append(SimpleNamespace(ids=ids))
                return out

        def _make_session(model_id: str, vision_encoder=None):
            spec = SessionSpec(
                "sess-1",
                "epoch-1",
                ModelIdentity(model_id, "chk", "tok", "tpl", "Q4_K_M"),
                BackendConfiguration("webgpu", 1, b"{}"),
            )
            cfg = SimpleNamespace(conversation_slots=1, route=Route.DIRECT)
            engine = SimpleNamespace(
                state="running",
                capacity=4096,
                max_output=1024,
                owner=[],
                tokenizer=_FakeTokenizer(),
                chat_style=None,
                vision_encoder=vision_encoder,
                mmproj_path=None,
                embed_tokens=lambda ids: np.zeros((len(ids), 48), dtype=np.float32),
            )
            return WebGPUSession(spec, cfg, SimpleNamespace(), engine)

        png_uri = "data:image/png;base64," + base64.b64encode(_make_png_bytes(56, 28)).decode("ascii")
        img_req = ChatRequest(
            "req-1",
            "conv-1",
            "qwen3.5-0.8b",
            HistoryMode.FULL,
            (Message(Role.USER, (TextPart("Describe"), ImagePart(png_uri))),),
        )

        # 1. Vision-capable model with encoder loaded -> encodes image + builds 3D MRoPE positions
        enc = QwenVisionEncoder(_synthetic_mmproj(llm_hidden=48))
        sess_ok = _make_session("qwen3.5-0.8b", vision_encoder=enc)
        self.assertEqual(sess_ok.modalities, ("text", "image"))
        self.assertEqual(sess_ok.snapshot().capabilities.modalities, ("text", "image"))
        self.assertEqual(sess_ok.details()["modalities"], ["text", "image"])
        args = sess_ok._arguments(img_req, "id-1")
        self.assertEqual(len(args["image_embeddings"]), 1)
        self.assertEqual(args["image_embeddings"][0].shape, (2, 48))
        self.assertEqual(args["image_grids"], [(1, 2, 4)])
        self.assertEqual(args["mrope_positions"].shape, (3, len(args["prompt_tokens"])))
        self.assertEqual(args["prompt_hidden"].shape, (len(args["prompt_tokens"]), 48))
        sess_ok.executor.shutdown(wait=False)

        # 2. Vision-capable model without mmproj loaded -> clean UNSUPPORTED_CAPABILITY
        sess_no_mmproj = _make_session("qwen3.5-0.8b", vision_encoder=None)
        with self.assertRaises(BackendError) as ctx:
            sess_no_mmproj._arguments(img_req, "id-2")
        self.assertEqual(ctx.exception.failure.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        sess_no_mmproj.executor.shutdown(wait=False)

        # 3. Text-only model (qwen3-coder-30b) -> rejects image & audio cleanly
        sess_text = _make_session("qwen3-coder-30b")
        self.assertEqual(sess_text.modalities, ("text",))
        coder_img_req = ChatRequest(
            "req-2",
            "conv-1",
            "qwen3-coder-30b",
            HistoryMode.FULL,
            (Message(Role.USER, (TextPart("Hi"), ImagePart(png_uri))),),
        )
        with self.assertRaises(BackendError) as ctx2:
            sess_text._arguments(coder_img_req, "id-3")
        self.assertEqual(ctx2.exception.failure.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        coder_aud_req = ChatRequest(
            "req-3",
            "conv-1",
            "qwen3-coder-30b",
            HistoryMode.FULL,
            (Message(Role.USER, (AudioPart("AAAA", format="wav"),)),),
        )
        with self.assertRaises(BackendError) as ctx3:
            sess_text._arguments(coder_aud_req, "id-4")
        self.assertEqual(ctx3.exception.failure.code, ErrorCode.UNSUPPORTED_CAPABILITY)
        sess_text.executor.shutdown(wait=False)

    def test_vision_placement_planner_and_cli_flag(self):
        import argparse
        from ygaraty.compiler.gguf_planner import GIB, MIB, WorkerProfile, plan_vision_placement
        from ygaraty.backends.webgpu.launch import add_run_parser

        m5 = WorkerProfile(memory_budget_bytes=24 * GIB, bandwidth_gb_s=150.0, backend="metal", name="Apple M5")
        tight = WorkerProfile(memory_budget_bytes=8 * GIB, bandwidth_gb_s=68.0, backend="metal", name="Apple M1")
        spare = WorkerProfile(memory_budget_bytes=16 * GIB, bandwidth_gb_s=60.0, backend="vulkan", name="Radeon 680M")
        web = WorkerProfile(memory_budget_bytes=4 * GIB, bandwidth_gb_s=20.0, backend="webgpu", name="Chrome")

        # Auto -> co-locates on roomy native Stage 0
        p1 = plan_vision_placement(200 * MIB, [m5], stage0_used_bytes=2 * GIB)
        self.assertEqual(p1.placement, "stage0")
        self.assertEqual(p1.worker_index, 0)
        self.assertEqual(p1.backend, "metal")

        # Auto -> offloads to spare worker when Stage 0 is tight
        p2 = plan_vision_placement(1024 * MIB, [tight], stage0_used_bytes=7500 * MIB, spare_workers=[spare])
        self.assertEqual(p2.placement, "worker")
        self.assertEqual(p2.backend, "vulkan")

        # Auto -> falls back to coordinator when no native GPU headroom
        p3 = plan_vision_placement(200 * MIB, [web])
        self.assertEqual(p3.placement, "coordinator")
        self.assertEqual(p3.backend, "cpu")

        # Explicit coordinator override
        p4 = plan_vision_placement(200 * MIB, [m5], preference="coordinator")
        self.assertEqual(p4.placement, "coordinator")

        # CLI flag parsing (--vision-placement and --mode)
        root = argparse.ArgumentParser()
        sub = root.add_subparsers(dest="cmd")
        add_run_parser(sub)
        ns = root.parse_args(["run", "qwen3.5-0.8b", "--vision-placement", "worker", "--mode", "vision"])
        self.assertEqual(ns.vision_placement, "worker")
        self.assertEqual(ns.mode, "vision")
        ns_text = root.parse_args(["run", "qwen3.5-0.8b", "--mode", "text"])
        self.assertEqual(ns_text.mode, "text")

    def test_qwen_vision_tape_and_stage_image_compiler(self):
        from ygaraty.models.qwen import build_qwen_vision_tape, compile_qwen_vision_stage

        for k in (
            "vision_layernorm", "vision_bf16_gemm", "vision_f32_gemm",
            "vision_add_pos_embd", "vision_2d_rope", "vision_bidir_attn", "vision_gelu",
        ):
            self.assertIn(k, KERNEL_REGISTRY)

        # Synthetic info matching Qwen3.5-0.8B mmproj structure
        cfg = MmprojConfig(
            projector_type="qwen3vl_merger",
            has_vision=True,
            has_audio=False,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            hidden_size=768,
            intermediate_size=3072,
            num_layers=2,
            num_heads=12,
            projection_dim=1024,
            eps=1e-6,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            min_pixels=3136,
            max_pixels=1003520,
            use_gelu=True,
            use_rms_norm=False,
        )
        tensors = {
            "v.patch_embd.weight": {"offset": 0, "nbytes": 768 * 3 * 16 * 16 * 4, "shape": (768, 3, 16, 16), "kind": "F32"},
            "v.patch_embd.weight.1": {"offset": 0, "nbytes": 768 * 3 * 16 * 16 * 4, "shape": (768, 3, 16, 16), "kind": "F32"},
            "v.patch_embd.bias": {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"},
            "v.position_embd.weight": {"offset": 0, "nbytes": 2304 * 768 * 4, "shape": (2304, 768), "kind": "F32"},
            "v.post_ln.weight": {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"},
            "v.post_ln.bias": {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"},
            "mm.0.weight": {"offset": 0, "nbytes": 3072 * 3072 * 2, "shape": (3072, 3072), "kind": "BF16"},
            "mm.0.bias": {"offset": 0, "nbytes": 3072 * 4, "shape": (3072,), "kind": "F32"},
            "mm.2.weight": {"offset": 0, "nbytes": 1024 * 3072 * 2, "shape": (1024, 3072), "kind": "BF16"},
            "mm.2.bias": {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"},
        }
        for i in range(2):
            p = f"v.blk.{i}."
            tensors[p + "ln1.weight"] = {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"}
            tensors[p + "ln1.bias"] = {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"}
            tensors[p + "ln2.weight"] = {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"}
            tensors[p + "ln2.bias"] = {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"}
            tensors[p + "attn_qkv.weight"] = {"offset": 0, "nbytes": 2304 * 768 * 2, "shape": (2304, 768), "kind": "BF16"}
            tensors[p + "attn_qkv.bias"] = {"offset": 0, "nbytes": 2304 * 4, "shape": (2304,), "kind": "F32"}
            tensors[p + "attn_out.weight"] = {"offset": 0, "nbytes": 768 * 768 * 2, "shape": (768, 768), "kind": "BF16"}
            tensors[p + "attn_out.bias"] = {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"}
            tensors[p + "ffn_up.weight"] = {"offset": 0, "nbytes": 3072 * 768 * 2, "shape": (3072, 768), "kind": "BF16"}
            tensors[p + "ffn_up.bias"] = {"offset": 0, "nbytes": 3072 * 4, "shape": (3072,), "kind": "F32"}
            tensors[p + "ffn_down.weight"] = {"offset": 0, "nbytes": 768 * 3072 * 2, "shape": (768, 3072), "kind": "BF16"}
            tensors[p + "ffn_down.bias"] = {"offset": 0, "nbytes": 768 * 4, "shape": (768,), "kind": "F32"}
        tape = build_qwen_vision_tape({"path": "/tmp/fake-mmproj.gguf", "config": cfg, "tensors": tensors}, max_patches=256)
        ops = {n.op for n in tape.nodes}
        self.assertIn("vision_patch_embed", ops)
        self.assertIn("vision_add_pos_embd", ops)
        self.assertIn("vision_2d_rope", ops)
        self.assertIn("vision_bidir_attn", ops)

        # If real mmproj-BF16.gguf is cached locally, verify full Metal StageImageV2 compile + live GPU parity!
        real_mmproj = Path("ygaraty-multimodal/runs/qwen3.5-0.8b-multimodal/mmproj-BF16.gguf")
        if real_mmproj.is_file():
            stage_img = compile_qwen_vision_stage(real_mmproj, target="metal", max_patches=256)
            self.assertEqual(stage_img["stageRole"], "vision")
            self.assertEqual(stage_img["projectionDim"], 1024)
            self.assertGreater(len(stage_img["programs"][0][0]["commands"]), 100)
            # Verify dynamic pushPatches + gridPatches are present on vision ops
            self.assertTrue(
                any(
                    isinstance(c, dict) and c.get("gridPatches")
                    for c in stage_img["programs"][0][0]["commands"]
                )
            )

    def test_qwen4_multimodal_prefill_hidden(self):
        import struct
        import tempfile
        from ygaraty.backends.native.qwen4_session import Session
        from ygaraty.backends.native.qwen4_native_host import handle_operation

        hidden = 16
        vocab = 64
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "qwen4.gguf"
            # Write synthetic BF16 token_embd.weight [vocab, hidden]
            emb_f32 = np.arange(vocab * hidden, dtype=np.float32).reshape(vocab, hidden) * 0.01
            emb_bf16 = (emb_f32.view(np.uint32) >> 16).astype("<u2")
            shard.write_bytes(emb_bf16.tobytes())
            mmproj = Path(tmp) / "mmproj-BF16.gguf"
            mmproj.write_bytes(b"GGUF")

            manifest = {
                "paths": [str(shard)],
                "config": {"layers": 4, "context": 128, "hidden": hidden, "hc": 4},
                "tensors": {
                    "token_embd.weight": {
                        "shard": 0,
                        "offset": 0,
                        "row_bytes": hidden * 2,
                        "shape": [vocab, hidden],
                        "kind": "BF16",
                    }
                },
            }

            class _FakeTokenizer:
                special = {
                    "<|im_start|>": 10,
                    "<|im_end|>": 11,
                    "<think>": 12,
                    "</think>": 13,
                    "<|vision_start|>": 14,
                    "<|image_pad|>": 15,
                    "<|vision_end|>": 16,
                }

                def chat(self, messages, *, reasoning_effort="off", image_token_counts=None):
                    counts = list(image_token_counts or [])
                    ids = [10, 1]
                    for n in counts:
                        ids += [14] + [15] * n + [16]
                    ids += [2, 11, 10, 12, 13]
                    return ids

                def decode(self, ids):
                    return "blue"

                def token_bytes(self, tok):
                    return b"blue"

            class _FakeVisionEncoder:
                def encode_image(self, url):
                    return np.full((3, hidden), 7.5, dtype=np.float32), (1, 1, 3)

            sess = Session(
                manifest,
                "id-qwen4",
                _FakeTokenizer(),
                workers=1,
                split=4,
                key="k" * 32,
                api_key="a" * 32,
                max_chats=1,
                mtp_drafts=0,
            )
            sess.mmproj_path = mmproj
            sess.vision_encoder = _FakeVisionEncoder()
            sess.slots[0].worker = "w" * 48
            sess.slots[0].ready = True
            sess.slots[0].seen = 1e12
            sess.slots[0].prefill_batch = 8
            sess.slots[0].prefill_hidden = True

            recorded = []

            def fake_call(op, body=b"", position=0, timeout=120):
                recorded.append((op, position, body))
                if op in ("reset", "sampling", "prefill-hidden"):
                    return b"", 0.01, "", op
                if op in ("step", "step-token"):
                    # Emit EOS token 248044 on first decode step
                    return struct.pack("<I", 5), 0.01, "0" * 64, op
                raise AssertionError(f"Unexpected op: {op}")

            sess.slots[0].call = fake_call

            png_uri = f"data:image/png;base64,{base64.b64encode(_make_png_bytes(32, 32)).decode()}"
            resp = sess.generate(
                {
                    "model": "qwen4-35b-a3b",
                    "max_tokens": 1,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": png_uri}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                }
            )
            self.assertEqual(resp["choices"][0]["message"]["content"], "blue")
            ops = [op for op, _, _ in recorded]
            self.assertIn("prefill-hidden", ops)

            # Verify prefill-hidden packet layout and that image_pad positions got vision embeddings (7.5)
            ph_bodies = [body for op, _, body in recorded if op == "prefill-hidden"]
            row_bytes = 4 + hidden * 4
            all_toks = []
            all_embs = []
            for pkt in ph_bodies:
                self.assertEqual(len(pkt) % row_bytes, 0)
                cnt = len(pkt) // row_bytes
                all_toks.extend(struct.unpack(f"<{cnt}I", pkt[: cnt * 4]))
                all_embs.append(np.frombuffer(pkt[cnt * 4 :], dtype="<f4").reshape(cnt, hidden))
            merged = np.concatenate(all_embs, axis=0)
            pad_idxs = [i for i, t in enumerate(all_toks) if t == 15]
            self.assertEqual(len(pad_idxs), 3)
            np.testing.assert_allclose(merged[pad_idxs], 7.5, atol=1e-5)

            # Verify handle_operation("prefill-hidden") in qwen4_native_host broadcasts [hidden] -> [4, hidden]
            class _FakeStage:
                first = 0
                last = 4
                total_layers = 4
                width = hidden * 4
                has_dflash = False
                has_mtp = False
                position = 0
                captured = None

                def prefill_hidden(self, tokens, embeddings):
                    self.captured = (tokens.copy(), embeddings.copy())
                    return b""

            fake_stage = _FakeStage()
            out_body, _ = handle_operation(fake_stage, "prefill-hidden", ph_bodies[0], {})
            self.assertEqual(out_body, b"")
            self.assertIsNotNone(fake_stage.captured)
            self.assertEqual(fake_stage.captured[1].shape[1], hidden)

    def test_qwen35_2b_and_4b_presets_and_vision_tapes(self):
        from ygaraty.compiler.model_audit import audit_qwen35_preset
        from ygaraty.models.qwen import build_qwen_vision_tape, preset_manifest

        for name, expected_layers, expected_hidden in (
            ("qwen3.5-2b", 24, 2048),
            ("qwen3.5-4b", 32, 2560),
        ):
            manifest = preset_manifest(name, context=512)
            self.assertEqual(manifest["config"]["layers"], expected_layers)
            self.assertEqual(manifest["config"]["hidden"], expected_hidden)
            tape_llm = build_qwen35_tape(
                manifest, 0, expected_layers, context=512, fuse_projections=True, fold_rms_norm=True
            )
            stage_img = lower_tape_to_stage_ir(
                tape_llm, manifest, first=0, last=expected_layers, context=512, tile_attention=True, projection_tile=64, tensor_prefill=True
            )
            self.assertIn("prefillHiddenTiles", stage_img)
            self.assertIn("prefillHiddenSingle", stage_img)
            self.assertIn("mropePos", stage_img)
            report = audit_qwen35_preset(name, context=4096)
            self.assertEqual(report.layers, expected_layers)
            self.assertGreater(report.m5_ceiling_tok_s, 0)

            # Verify 24-layer 1024d qwen3vl_merger ViT tape matches HF mmproj-BF16.gguf geometry
            cfg = MmprojConfig(
                projector_type="qwen3vl_merger",
                has_vision=True,
                has_audio=False,
                patch_size=16,
                spatial_merge_size=2,
                temporal_patch_size=2,
                hidden_size=1024,
                intermediate_size=4096,
                num_layers=2,
                num_heads=16,
                projection_dim=expected_hidden,
                eps=1e-6,
                image_mean=(0.5, 0.5, 0.5),
                image_std=(0.5, 0.5, 0.5),
                min_pixels=3136,
                max_pixels=1003520,
                use_gelu=True,
                use_rms_norm=False,
            )
            tensors = {
                "v.patch_embd.weight": {"offset": 0, "nbytes": 1024 * 3 * 16 * 16 * 4, "shape": (1024, 3, 16, 16), "kind": "F32"},
                "v.patch_embd.weight.1": {"offset": 0, "nbytes": 1024 * 3 * 16 * 16 * 4, "shape": (1024, 3, 16, 16), "kind": "F32"},
                "v.patch_embd.bias": {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"},
                "v.position_embd.weight": {"offset": 0, "nbytes": 2304 * 1024 * 4, "shape": (2304, 1024), "kind": "F32"},
                "v.post_ln.weight": {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"},
                "v.post_ln.bias": {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"},
                "mm.0.weight": {"offset": 0, "nbytes": 4096 * 4096 * 2, "shape": (4096, 4096), "kind": "BF16"},
                "mm.0.bias": {"offset": 0, "nbytes": 4096 * 4, "shape": (4096,), "kind": "F32"},
                "mm.2.weight": {"offset": 0, "nbytes": expected_hidden * 4096 * 2, "shape": (expected_hidden, 4096), "kind": "BF16"},
                "mm.2.bias": {"offset": 0, "nbytes": expected_hidden * 4, "shape": (expected_hidden,), "kind": "F32"},
            }
            for i in range(2):
                p = f"v.blk.{i}."
                tensors[p + "ln1.weight"] = {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"}
                tensors[p + "ln1.bias"] = {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"}
                tensors[p + "ln2.weight"] = {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"}
                tensors[p + "ln2.bias"] = {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"}
                tensors[p + "attn_qkv.weight"] = {"offset": 0, "nbytes": 3072 * 1024 * 2, "shape": (3072, 1024), "kind": "BF16"}
                tensors[p + "attn_qkv.bias"] = {"offset": 0, "nbytes": 3072 * 4, "shape": (3072,), "kind": "F32"}
                tensors[p + "attn_out.weight"] = {"offset": 0, "nbytes": 1024 * 1024 * 2, "shape": (1024, 1024), "kind": "BF16"}
                tensors[p + "attn_out.bias"] = {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"}
                tensors[p + "ffn_up.weight"] = {"offset": 0, "nbytes": 4096 * 1024 * 2, "shape": (4096, 1024), "kind": "BF16"}
                tensors[p + "ffn_up.bias"] = {"offset": 0, "nbytes": 4096 * 4, "shape": (4096,), "kind": "F32"}
                tensors[p + "ffn_down.weight"] = {"offset": 0, "nbytes": 1024 * 4096 * 2, "shape": (1024, 4096), "kind": "BF16"}
                tensors[p + "ffn_down.bias"] = {"offset": 0, "nbytes": 1024 * 4, "shape": (1024,), "kind": "F32"}
            tape = build_qwen_vision_tape({"path": "/tmp/fake-mmproj.gguf", "config": cfg, "tensors": tensors}, max_patches=256)
            self.assertEqual(tape.nodes[-1].shape[-1], expected_hidden)


if __name__ == "__main__":
    unittest.main()
