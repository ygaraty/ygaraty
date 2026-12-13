"""Unit tests for Bienenelfe-Mini (bienenelfe1) Tape lowering, validation, and .lan bootstrap."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ygaraty.backends.webgpu.checkpoints import families
from ygaraty.models.bienenelfe_tape import (
    build_bienenelfe_tape,
    compile_bienenelfe_direct_stage,
)


def _synthetic_bienenelfe_manifest(layers: int = 5) -> dict:
    hidden = 1024
    heads = 20
    kv_heads = 2
    head_dim = 128
    experts = 384
    top_k = 6
    expert_ffn = 192
    shared_ffn = 192
    vocab = 128000
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim

    def _entry(shape, kind, row_bytes):
        rows = shape[0] if len(shape) == 2 else (shape[0] * shape[1] if len(shape) == 3 else 1)
        return {
            "shard": 0,
            "offset": 0,
            "nbytes": rows * row_bytes,
            "row_bytes": row_bytes,
            "shape": list(shape),
            "kind": kind,
        }

    # Block sizes: Q4_K=144/256, Q6_K=210/256, Q8_0=34/32, Q5_0=22/32, F32=4/1
    tensors = {
        "token_embd.weight": _entry((vocab, hidden), "Q4_K", (hidden // 256) * 144),
        "output.weight": _entry((vocab, hidden), "Q6_K", (hidden // 256) * 210),
        "output_norm.weight": _entry((hidden,), "F32", hidden * 4),
    }
    for i in range(layers):
        p = f"blk.{i}."
        down_kind = "Q8_0" if i % 2 == 0 else "Q5_0"
        down_rb = (expert_ffn // 32) * (34 if down_kind == "Q8_0" else 22)
        tensors[p + "attn_norm.weight"] = _entry((hidden,), "F32", hidden * 4)
        tensors[p + "post_attention_norm.weight"] = _entry((hidden,), "F32", hidden * 4)
        tensors[p + "ffn_norm.weight"] = _entry((hidden,), "F32", hidden * 4)
        tensors[p + "post_ffw_norm.weight"] = _entry((hidden,), "F32", hidden * 4)
        tensors[p + "attn_q_norm.weight"] = _entry((head_dim,), "F32", head_dim * 4)
        tensors[p + "attn_k_norm.weight"] = _entry((head_dim,), "F32", head_dim * 4)
        tensors[p + "attn_q.weight"] = _entry((q_dim, hidden), "Q4_K", (hidden // 256) * 144)
        tensors[p + "attn_k.weight"] = _entry((kv_dim, hidden), "Q4_K", (hidden // 256) * 144)
        tensors[p + "attn_v.weight"] = _entry((kv_dim, hidden), "Q6_K", (hidden // 256) * 210)
        tensors[p + "attn_output.weight"] = _entry((hidden, q_dim), "Q4_K", (q_dim // 256) * 144)
        tensors[p + "ffn_gate_inp.weight"] = _entry((experts, hidden), "F32", hidden * 4)
        tensors[p + "exp_probs_b.bias"] = _entry((experts,), "F32", experts * 4)
        tensors[p + "ffn_gate_exps.weight"] = _entry((experts, expert_ffn, hidden), "Q4_K", (hidden // 256) * 144)
        tensors[p + "ffn_up_exps.weight"] = _entry((experts, expert_ffn, hidden), "Q4_K", (hidden // 256) * 144)
        tensors[p + "ffn_down_exps.weight"] = _entry((experts, hidden, expert_ffn), down_kind, down_rb)
        tensors[p + "ffn_gate_shexp.weight"] = _entry((shared_ffn, hidden), "Q4_K", (hidden // 256) * 144)
        tensors[p + "ffn_up_shexp.weight"] = _entry((shared_ffn, hidden), "Q4_K", (hidden // 256) * 144)
        tensors[p + "ffn_down_shexp.weight"] = _entry((hidden, shared_ffn), down_kind, down_rb)

    return {
        "paths": ["/tmp/bienenelfe-test.gguf"],
        "config": {
            "family": "bienenelfe1",
            "layers": layers,
            "hidden": hidden,
            "intermediate": top_k * 2 * expert_ffn,
            "expert_ffn": expert_ffn,
            "shared_ffn": shared_ffn,
            "experts": experts,
            "top_k": top_k,
            "norm_topk": False,
            "hc": 1,
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "window": 513,
            "sliding": [(i % 5) != 4 for i in range(layers)],
            "rope_base": 2000.0,
            "rotary": head_dim,
            "eps": 1e-6,
            "vocab": vocab,
            "tied_embeddings": False,
            "context": 2048,
            "recurrent": [False] * layers,
        },
        "tensors": tensors,
    }


class BienenelfeTests(unittest.TestCase):
    def test_tape_and_portable_stage_lowering(self):
        manifest = _synthetic_bienenelfe_manifest(layers=5)
        tape = build_bienenelfe_tape(manifest, 0, 5, context=2048)
        attn_nodes = [n for n in tape.nodes if n.op == "qwen3moe_attention"]
        self.assertEqual(len(attn_nodes), 5)
        # Layers 0..3: sliding window 513 with RoPE; layer 4: full causal NoPE (rotary=0, window=0)
        for idx in range(4):
            self.assertEqual(attn_nodes[idx].attrs["window"], 513)
            self.assertEqual(attn_nodes[idx].attrs["rotary"], 128)
        self.assertEqual(attn_nodes[4].attrs["window"], 0)
        self.assertEqual(attn_nodes[4].attrs["rotary"], 0)

        portable = compile_bienenelfe_direct_stage(manifest, 0, 5, target="portable", context=2048)
        kernels = {s["kernel"] for s in portable["shaders"] if isinstance(s, dict) and "kernel" in s}
        for expected in (
            "q3moe_qk",
            "q3moe_attention_tile",
            "q3moe_attention_merge",
            "q3moe_norm_router",
            "q3moe_topk_sigmoid_bias",
            "q3moe_fgu_q4k",
            "q3moe_down_res_q8_0",
            "q3moe_down_res_q5_0",
            "q3moe_shexp_fgu_q4k",
            "q3moe_shexp_down_q8_0",
            "q3moe_shexp_down_q5_0",
            "q3moe_post_norm_res",
        ):
            self.assertIn(expected, kernels)

    def test_family_check_accepts_bienenelfe1_layout(self):
        manifest = _synthetic_bienenelfe_manifest(layers=5)
        cfg = {
            "model_type": "bienenelfe1",
            "num_hidden_layers": 5,
            "hidden_size": 1024,
            "num_attention_heads": 20,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 128000,
            "num_experts": 384,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 192,
            "shared_expert_intermediate_size": 192,
            "norm_topk_prob": False,
            "rope_theta": 2000.0,
            "rms_norm_eps": 1e-6,
            "use_sliding_window": True,
            "sliding_window": 513,
            "layer_types": ["sliding_attention"] * 4 + ["full_attention"],
            "tie_word_embeddings": False,
        }
        tensors = {
            name: SimpleNamespace(shape=tuple(info["shape"]), kind=info["kind"])
            for name, info in manifest["tensors"].items()
        }
        header = SimpleNamespace(
            architecture=lambda: "bienenelfe1",
            get=lambda k, d=None: {
                "block_count": 5,
                "attention.sliding_window_pattern": [True, True, True, True, False],
                "context_length": 262144,
            }.get(k, d),
            tensors=tensors,
        )
        fam = families.detect(cfg, header)
        self.assertEqual(fam.name, "kolibri1")
        errors = [f for f in fam.check(cfg, header) if f["level"] == "error"]
        self.assertEqual(errors, [])

    def test_bootstrap_allows_lan_dir_in_fresh_workspace(self):
        from ygaraty.backends.webgpu.bootstrap import Bootstrap
        from ygaraty.backends.webgpu.launch import ModelProfile

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            (ws / ".lan").mkdir(parents=True)
            (ws / ".lan" / "cert.pem").write_text("dummy")
            profile = ModelProfile("bienenelfe-mini", "kolibri1", 50, (0, 50), 9, "test", "test")
            b = Bootstrap(profile, Path(tmp), ws, "missing.gguf", 2048, 32, "127.0.0.1", 8000)
            # Should pass the workspace emptiness check and fail later on missing checkpoint files,
            # NOT with "Workspace is incomplete or unrelated".
            with self.assertRaises(ValueError) as ctx:
                b.prepare()
            self.assertNotIn("Workspace is incomplete or unrelated", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
