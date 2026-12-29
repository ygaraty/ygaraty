"""Unit and live Metal GPU-vs-CPU parity tests for `aspaslabs/pascal-mini-base` (`aspas_rlm_v11`)."""

from __future__ import annotations

import http.client
import json
import platform
import struct
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ygaraty.backends.webgpu.catalog import catalog


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        c = np.ascontiguousarray(arr, dtype=np.float32)
        raw = c.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def _make_mini_pascal_checkpoint(root: Path) -> tuple[Path, dict[str, Any], dict[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    cfg = {
        "name": "pascal-mini-test",
        "architecture": "aspas_rlm_v11",
        "vocab_size": 64,
        "hidden_size": 64,
        "num_prelude_layers": 1,
        "num_recurrent_layers": 2,
        "num_coda_layers": 1,
        "default_num_loops": 2,
        "experimental_max_loops": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_routed_experts": 6,
        "num_shared_experts": 1,
        "experts_per_token": 2,
        "expert_intermediate_size": 32,
        "shared_expert_intermediate_size": 16,
        "dense_intermediate_size": 64,
        "activation": "swiglu",
        "normalization": "rmsnorm",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "position_encoding": "rope",
        "rope_theta": 500000.0,
        "sliding_window": 32,
        "global_attention_logical_layers": [0, 2, 4, 5],
        "tie_word_embeddings": True,
        "router_norm_topk": True,
    }
    D = cfg["hidden_size"]
    V = cfg["vocab_size"]
    q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
    kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]
    I_dense = cfg["dense_intermediate_size"]
    I_exp = cfg["expert_intermediate_size"]
    I_sh = cfg["shared_expert_intermediate_size"]
    E = cfg["num_routed_experts"]

    def w(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "embed.weight": w((V, D), 0.15),
        "final_norm.weight": (1.0 + w((D,), 0.05)).astype(np.float32),
        "core.alpha": np.array([0.85, 0.72, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        "core.loop_embed": w((6, D), 0.05),
    }

    def add_attn(prefix: str) -> None:
        tensors[f"{prefix}.attn_norm.weight"] = (1.0 + w((D,), 0.05)).astype(np.float32)
        tensors[f"{prefix}.attn.q_proj.weight"] = w((q_dim, D))
        tensors[f"{prefix}.attn.k_proj.weight"] = w((kv_dim, D))
        tensors[f"{prefix}.attn.v_proj.weight"] = w((kv_dim, D))
        tensors[f"{prefix}.attn.o_proj.weight"] = w((D, q_dim))

    for p in ("prelude.0", "coda.0"):
        add_attn(p)
        tensors[f"{p}.ffn_norm.weight"] = (1.0 + w((D,), 0.05)).astype(np.float32)
        tensors[f"{p}.ffn.gate_up.weight"] = w((2 * I_dense, D))
        tensors[f"{p}.ffn.down.weight"] = w((D, I_dense))

    for b in range(cfg["num_recurrent_layers"]):
        p = f"core.blocks.{b}"
        add_attn(p)
        tensors[f"{p}.ffn_norm.weight"] = (1.0 + w((D,), 0.05)).astype(np.float32)
        tensors[f"{p}.ffn.router.weight"] = w((E, D), 0.2)
        tensors[f"core.pass_params.0.{b}.router.weight"] = w((E, D), 0.2)
        # Note exact checkpoint layout: [E, D, 2*I_exp] and [E, I_exp, D]
        tensors[f"{p}.ffn.experts.w_gate_up"] = w((E, D, 2 * I_exp))
        tensors[f"{p}.ffn.experts.w_down"] = w((E, I_exp, D))
        tensors[f"{p}.ffn.shared.gate_up.weight"] = w((2 * I_sh, D))
        tensors[f"{p}.ffn.shared.down.weight"] = w((D, I_sh))

    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    _write_safetensors(root / "model.safetensors", tensors)
    return root, cfg, tensors


def _pascal_forward_numpy(
    token_ids: list[int], cfg: dict[str, Any], W: dict[str, np.ndarray]
) -> np.ndarray:
    """Exact NumPy FP32 reference for Equations (1)-(5) of Pascal Technical Report."""
    eps = float(cfg["rms_norm_eps"])
    qh = int(cfg["num_attention_heads"])
    kvh = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    theta = float(cfg["rope_theta"])
    T = len(token_ids)

    def rms_norm(x: np.ndarray, g: np.ndarray) -> np.ndarray:
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * g

    def rope(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        half = hd // 2
        inv = theta ** (-2.0 * np.arange(half, dtype=np.float32) / hd)
        pos = np.arange(T, dtype=np.float32)[:, None]
        ang = pos * inv[None, :]
        c = np.cos(ang)[:, None, :]
        s = np.sin(ang)[:, None, :]
        x0, x1 = out[..., :half].copy(), out[..., half:].copy()
        out[..., :half] = x0 * c - x1 * s
        out[..., half:] = x0 * s + x1 * c
        return out

    def silu(v: np.ndarray) -> np.ndarray:
        return v / (1.0 + np.exp(-v))

    def attn_block(x: np.ndarray, prefix: str) -> np.ndarray:
        h = rms_norm(x, W[f"{prefix}.attn_norm.weight"])
        q = rope((h @ W[f"{prefix}.attn.q_proj.weight"].T).reshape(T, qh, hd))
        k = rope((h @ W[f"{prefix}.attn.k_proj.weight"].T).reshape(T, kvh, hd))
        v = (h @ W[f"{prefix}.attn.v_proj.weight"].T).reshape(T, kvh, hd)
        out = np.zeros((T, qh, hd), dtype=np.float32)
        scale = 1.0 / np.sqrt(hd)
        for t in range(T):
            for h_i in range(qh):
                kv_i = h_i // (qh // kvh)
                scores = (k[: t + 1, kv_i] @ q[t, h_i]) * scale
                scores -= np.max(scores)
                p = np.exp(scores)
                p /= np.sum(p)
                out[t, h_i] = p @ v[: t + 1, kv_i]
        return x + out.reshape(T, qh * hd) @ W[f"{prefix}.attn.o_proj.weight"].T

    def dense_ffn(x: np.ndarray, prefix: str) -> np.ndarray:
        h = rms_norm(x, W[f"{prefix}.ffn_norm.weight"])
        gu = h @ W[f"{prefix}.ffn.gate_up.weight"].T
        mid = gu.shape[-1] // 2
        act = silu(gu[:, :mid]) * gu[:, mid:]
        return x + act @ W[f"{prefix}.ffn.down.weight"].T

    def moe_ffn(x: np.ndarray, b: int, r: int) -> np.ndarray:
        p = f"core.blocks.{b}"
        h = rms_norm(x, W[f"{p}.ffn_norm.weight"])
        rname = f"{p}.ffn.router.weight" if r == 0 else f"core.pass_params.{r - 1}.{b}.router.weight"
        logits = h @ W[rname].T
        logits -= np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        w_gu = W[f"{p}.ffn.experts.w_gate_up"]  # [E, D, 2*I]
        w_dn = W[f"{p}.ffn.experts.w_down"]     # [E, I, D]
        I_exp = w_dn.shape[1]
        out = np.zeros_like(x)
        for t in range(T):
            top2 = np.argsort(probs[t])[::-1][:2]
            tw = probs[t, top2]
            tw = tw / np.sum(tw)
            for e, wt in zip(top2, tw):
                gu = h[t] @ w_gu[e]
                act = silu(gu[:I_exp]) * gu[I_exp:]
                out[t] += wt * (act @ w_dn[e])
        # Shared expert
        s_gu = h @ W[f"{p}.ffn.shared.gate_up.weight"].T
        smid = s_gu.shape[-1] // 2
        s_act = silu(s_gu[:, :smid]) * s_gu[:, smid:]
        out += s_act @ W[f"{p}.ffn.shared.down.weight"].T
        return x + out

    # 1. Embed + Prelude
    h0 = W["embed.weight"][token_ids].copy()
    for i in range(cfg["num_prelude_layers"]):
        h0 = attn_block(h0, f"prelude.{i}")
        h0 = dense_ffn(h0, f"prelude.{i}")

    # 2. Recurrent Core (R=2 passes)
    h = np.zeros_like(h0)
    for r in range(cfg["default_num_loops"]):
        u = h + W["core.alpha"][r] * h0 + W["core.loop_embed"][r][None, :]
        for b in range(cfg["num_recurrent_layers"]):
            u = attn_block(u, f"core.blocks.{b}")
            u = moe_ffn(u, b, r)
        h = u

    # 3. Coda + Final Norm + Tied LM Head
    x = h
    for i in range(cfg["num_coda_layers"]):
        x = attn_block(x, f"coda.{i}")
        x = dense_ffn(x, f"coda.{i}")
    x_norm = rms_norm(x[-1:], W["final_norm.weight"])[0]
    return x_norm @ W["embed.weight"].T


class TestPascalRLM(unittest.TestCase):
    def test_catalog_contains_pascal_mini_base(self) -> None:
        rows = {r["model"]: r for r in catalog()}
        self.assertIn("pascal-mini-base", rows)
        row = rows["pascal-mini-base"]
        self.assertEqual(row["family"], "aspas_rlm_v11")
        self.assertEqual(row["layers"], 12)

    @unittest.skipUnless(platform.system() == "Darwin", "Metal GPU parity test requires macOS")
    def test_live_metal_gpu_parity_recurrent_moe(self) -> None:
        from ygaraty.backends.native.pascal_runner import PascalMetalEngine

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg, weights = _make_mini_pascal_checkpoint(Path(tmp))
            engine = PascalMetalEngine(root, context=64, batch_sizes=(1, 4))
            try:
                toks = [3, 17, 42, 9, 25]
                engine.reset()
                # Prefill 4 tokens as a batch, then decode the 5th token with LM head
                engine.step(0, toks[:4], include_head=False)
                gpu_logits, _ = engine.step(4, [toks[4]], include_head=True, return_logits=True)
                assert isinstance(gpu_logits, np.ndarray)

                ref_logits = _pascal_forward_numpy(toks, cfg, weights)
                cos = float(
                    np.dot(gpu_logits, ref_logits)
                    / (np.linalg.norm(gpu_logits) * np.linalg.norm(ref_logits))
                )
                max_diff = float(np.max(np.abs(gpu_logits - ref_logits)))
                self.assertGreater(cos, 0.9999, f"cos={cos}, max_diff={max_diff}")
                self.assertLess(max_diff, 5e-3, f"max_diff={max_diff}, cos={cos}")
                self.assertEqual(int(np.argmax(gpu_logits)), int(np.argmax(ref_logits)))
            finally:
                engine.close()

    @unittest.skipUnless(platform.system() == "Darwin", "Metal GPU parity test requires macOS")
    def test_live_metal_multislot_continuous_batching_parity(self) -> None:
        """Verify 4 independent sequences decoded in ONE batched GPU pass match NumPy per-slot."""
        from ygaraty.backends.native.pascal_runner import PascalMetalEngine

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg, weights = _make_mini_pascal_checkpoint(Path(tmp))
            engine = PascalMetalEngine(root, context=64, slots=4, batch_sizes=(1, 4))
            try:
                seqs = [
                    [3, 17, 42, 9, 25],
                    [11, 2, 55, 19],
                    [60, 14, 7],
                    [28, 31, 4, 50, 12, 8],
                ]
                engine.reset()
                # Prefill each sequence into its own KV slot independently
                for s_id, seq in enumerate(seqs):
                    for pos, tok in enumerate(seq[:-1]):
                        engine.step(pos, [tok], slot_id=s_id, include_head=False)
                # Decode the final token of ALL 4 slots in ONE single continuous-batched GPU call!
                gpu_logits, _ = engine.step_batch(
                    [seq[-1] for seq in seqs],
                    [len(seq) - 1 for seq in seqs],
                    [0, 1, 2, 3],
                    include_head=True,
                    return_logits=True,
                )
                assert isinstance(gpu_logits, np.ndarray)
                self.assertEqual(gpu_logits.shape, (4, cfg["vocab_size"]))
                for s_id, seq in enumerate(seqs):
                    ref = _pascal_forward_numpy(seq, cfg, weights)
                    got = gpu_logits[s_id]
                    cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                    max_diff = float(np.max(np.abs(got - ref)))
                    self.assertGreater(cos, 0.9999, f"slot {s_id}: cos={cos}, max_diff={max_diff}")
                    self.assertLess(max_diff, 5e-3, f"slot {s_id}: max_diff={max_diff}")
                    self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)))
            finally:
                engine.close()

    def test_pascal_official_chat_session_streaming(self) -> None:
        from ygaraty.backends.native.muse_launch import muse_http_handler
        from ygaraty.backends.native.pascal_launch import PascalSession

        class FakeTok:
            def token_to_id(self, s: str) -> int | None:
                return 0 if s == "<|endoftext|>" else None

            def encode(self, text: str, add_special_tokens: bool = False) -> Any:
                return SimpleNamespace(ids=[5, 6])

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                m = {10: "Brasil", 11: "!", 12: " ok"}
                return "".join(m.get(i, "") for i in ids)

        class FakeEng:
            adapter = "Apple M5"
            backend = "metal"
            logical_layers = 12
            num_loops = 2
            loaded_bytes = 2_200_000_000
            context = 2048
            _prefill_progs = {1: None}

            def __init__(self) -> None:
                self._seq = iter([10, 11, 0])

            def reset(self) -> None:
                self._seq = iter([10, 11, 0])

            def step(self, pos: int, token_ids: list[int], *, include_head: bool = True, **_kw: Any):
                if not include_head:
                    return 0, 0.1
                return next(self._seq), 0.1

            def close(self) -> None:
                pass

        session = PascalSession(FakeEng(), FakeTok(), no_auth=True, context=2048)
        server = ThreadingHTTPServer(("127.0.0.1", 0), muse_http_handler(session))  # type: ignore[arg-type]
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/models")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            self.assertEqual(json.loads(r.read())["data"][0]["id"], "pascal-mini-base")

            body = json.dumps({
                "model": "pascal-mini-base",
                "messages": [{"role": "user", "content": "A diversidade linguística do "}],
                "stream": True,
                "max_tokens": 16,
            })
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            sse = r.read().decode("utf-8")
            self.assertIn("data: [DONE]", sse)
            self.assertIn("Brasil", sse)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
