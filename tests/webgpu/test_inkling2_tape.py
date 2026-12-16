"""Unit tests for Inkling-2 Native Metal/Vulkan Tape lowering (single-worker and 2-worker split)."""

from __future__ import annotations

import shutil
import unittest

from ygaraty.models.inkling2_tape import compile_inkling2_direct_stage, lower_inkling2_to_stage_ir


def _synthetic_inkling2_manifest(layers: int = 24) -> dict:
    hidden = 2304
    heads = 24
    kv_heads = 8
    head_dim = 128
    rel_dim = 16
    rel_extent = 1024
    vocab = 201024
    vocab_unpadded = 200058
    experts = 128
    top_k = 8
    expert_ffn = 1152
    conv = 4
    gate_rank = 64
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    r_dim = heads * rel_dim
    sliding = [(i % 6) != 5 for i in range(layers)]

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

    q8_h = (hidden // 32) * 34
    q8_q = (q_dim // 32) * 34
    iq4_h = (hidden // 32) * 18
    iq4_f = (expert_ffn // 32) * 18

    tensors = {
        "token_embd.weight": _entry((vocab, hidden), "Q8_0", q8_h),
        "token_embd_norm.weight": _entry((hidden,), "F32", hidden * 4),
        "output.weight": _entry((vocab, hidden), "Q8_0", q8_h),
        "output_norm.weight": _entry((hidden,), "F32", hidden * 4),
        "output_res_query.weight": _entry((hidden,), "F32", hidden * 4),
    }
    for i in range(layers):
        p = f"blk.{i}."
        is_sl = sliding[i]
        if i > 0:
            tensors[p + "attn_res_query.weight"] = _entry((1 if is_sl else 3, hidden), "F32", hidden * 4)
        if is_sl:
            tensors[p + "attn_norm.weight"] = _entry((hidden,), "F32", hidden * 4)
        else:
            for c in "qkv":
                tensors[p + f"attn_{c}_inp_norm.weight"] = _entry((hidden,), "F32", hidden * 4)
            tensors[p + "attn_k_conv_proj.weight"] = _entry((kv_heads * conv, hidden), "Q8_0", q8_h)
            tensors[p + "attn_v_conv_proj.weight"] = _entry((kv_heads * conv, hidden), "Q8_0", q8_h)
        tensors[p + "attn_q.weight"] = _entry((q_dim, hidden), "Q8_0", q8_h)
        tensors[p + "attn_k.weight"] = _entry((kv_dim, hidden), "Q8_0", q8_h)
        tensors[p + "attn_v.weight"] = _entry((kv_dim, hidden), "Q8_0", q8_h)
        tensors[p + "attn_rel.weight"] = _entry((r_dim, hidden), "Q8_0", q8_h)
        tensors[p + "attn_sink_proj.weight"] = _entry((heads, hidden), "Q8_0", q8_h)
        tensors[p + "attn_gate.weight"] = _entry((q_dim, hidden), "Q8_0", q8_h)
        tensors[p + "attn_output.weight"] = _entry((hidden, q_dim), "Q8_0", q8_q)
        tensors[p + "attn_k_conv.weight"] = _entry((kv_dim, conv), "F32", conv * 4)
        tensors[p + "attn_v_conv.weight"] = _entry((kv_dim, conv), "F32", conv * 4)
        tensors[p + "attn_post_conv.weight"] = _entry((hidden, conv), "F32", conv * 4)
        tensors[p + "attn_q_clip.weight"] = _entry((heads, head_dim), "F32", head_dim * 4)
        tensors[p + "attn_rel_clip.weight"] = _entry((heads, rel_dim), "F32", rel_dim * 4)
        tensors[p + "attn_rel_bias.weight"] = _entry((rel_extent, rel_dim), "F32", rel_dim * 4)
        tensors[p + "ffn_res_query.weight"] = _entry((hidden,), "F32", hidden * 4)
        tensors[p + "ffn_norm.weight"] = _entry((hidden,), "F32", hidden * 4)
        tensors[p + "ffn_post_conv.weight"] = _entry((hidden, conv), "F32", conv * 4)
        tensors[p + "ffn_gate_inp.weight"] = _entry((experts, hidden), "F32", hidden * 4)
        tensors[p + "exp_probs_b.bias"] = _entry((experts,), "F32", experts * 4)
        ek = "Q8_0" if i % 6 == 5 else "IQ4_NL"
        gu_rb = q8_h if ek == "Q8_0" else iq4_h
        dn_rb = ((expert_ffn // 32) * 34) if ek == "Q8_0" else iq4_f
        tensors[p + "ffn_gate_up_exps.weight"] = _entry((experts, 2 * expert_ffn, hidden), ek, gu_rb)
        tensors[p + "ffn_down_exps.weight"] = _entry((experts, hidden, expert_ffn), ek, dn_rb)
        if 6 <= i < 18:
            tensors[p + "loop_msg_query.weight"] = _entry((4, hidden), "F32", hidden * 4)
            for which in ("q", "k", "v", "ffn"):
                tensors[p + f"loop_{which}_ctrl_down.weight"] = _entry((gate_rank, 2 * hidden), "F32", 2 * hidden * 4)
                tensors[p + f"loop_{which}_ctrl_gain.weight"] = _entry((hidden, gate_rank), "F32", gate_rank * 4)
                tensors[p + f"loop_{which}_ctrl_forget.weight"] = _entry((hidden, gate_rank), "F32", gate_rank * 4)

    return {
        "paths": ["/tmp/inkling2-test.gguf"],
        "config": {
            "family": "inkling2",
            "layers": layers,
            "hidden": hidden,
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "vocab": vocab,
            "vocab_unpadded": vocab_unpadded,
            "experts": experts,
            "top_k": top_k,
            "expert_ffn": expert_ffn,
            "expert_scale": 8.0,
            "eps": 1e-6,
            "window": 1024,
            "sliding": sliding,
            "conv": conv,
            "res_block": 6,
            "rel_dim": rel_dim,
            "rel_extent": rel_extent,
            "qk_clip": 22.627416610717773,
            "rel_clip": 8.0,
            "log_floor": 8192,
            "log_alpha": 0.1,
            "situ_beta": 4.0,
            "situ_linear_beta": 25.0,
            "logit_cap": 30.0,
            "loop_start": 6,
            "loop_end": 18,
            "passes": 3,
            "gate_rank": gate_rank,
            "context": 2048,
        },
        "tensors": tensors,
    }


class Inkling2NativeTapeTests(unittest.TestCase):
    def test_single_worker_full_stage_lowering(self):
        manifest = _synthetic_inkling2_manifest(layers=24)
        portable = compile_inkling2_direct_stage(manifest, 0, 24, target="portable", context=2048)
        kernels = {s["kernel"] for s in portable["shaders"] if isinstance(s, dict) and "kernel" in s}
        for expected in (
            "ink_embed_q8_0",
            "ink_mix",
            "ink_mix_norm",
            "ink_ctrl_down",
            "ink_ctrl_mix",
            "ink_ctrl_down3",
            "ink_ctrl_mix3",
            "ink_rms_norm",
            "ink_rms_norm3",
            "ink_kv_conv_step",
            "ink_post_conv_stream",
            "ink_qkv_prep",
            "ink_rel_table",
            "ink_attention_tile",
            "ink_attention_merge",
            "ink_router_topk",
            "ink_fgu_iq4nl",
            "ink_fgu_q8_0",
            "ink_down_iq4nl",
            "ink_down_q8_0",
            "ink_stream_op",
            "ink_softcap",
            "ink_dense_gemv_q8_0",
            "ink_proj3_q8_0",
            "ink_gemm_q8_0",
            "ink_gemm_q8_0_t32",
            "ink_attn_b",
            "ink_fgu_iq4nl_b",
            "ink_down_iq4nl_b",
            "ink_moe_reduce_conv_stream_b",
        ):
            self.assertIn(expected, kernels)
        self.assertIn("ids", portable)
        self.assertIn("logits", portable)
        self.assertIn("token", portable)
        self.assertIn("prefillSingle", portable)
        self.assertIn("prefillFour", portable)
        self.assertIn("prefillTiles", portable)
        self.assertEqual(sorted(portable["prefillTiles"].keys()), ["128", "16", "64"])
        self.assertLess(
            len(portable["prefillSingle"][0]["commands"]),
            len(portable["programs"][0][0]["commands"]),
        )
        self.assertEqual(len(portable["recurrentStates"]), 48 * 3)

    def test_split_bundle_memory_matches_native_buffers(self):
        from ygaraty.backends.webgpu.memory import estimate_memory

        model = _synthetic_inkling2_manifest()
        tensors = {name: dict(meta, bytes=meta["nbytes"]) for name, meta in model["tensors"].items()}
        stages = [
            dict(layers=bounds, fixture=dict(max_tokens=64, max_positions=2048),
                 manifest=dict(config=model["config"], tensors=tensors))
            for bounds in ([0, 18], [18, 24])
        ]
        rows = estimate_memory(dict(stages=stages))
        for row in rows:
            first, last = row["layers"]
            image = lower_inkling2_to_stage_ir(model, first=first, last=last, context=2048)
            self.assertEqual(row["estimated"], sum(b["size"] for b in image["buffers"]))
            self.assertGreater(row["weights"], 0)
            self.assertGreater(row["state"], 0)
        self.assertGreater(rows[0]["state"], rows[1]["state"])

    @unittest.skipUnless(shutil.which("glslc"), "requires glslc")
    def test_vulkan_split_shaders_compile_with_top_k_macro(self):
        manifest = _synthetic_inkling2_manifest()
        image = compile_inkling2_direct_stage(
            manifest, 18, 24, target="vulkan", context=2048, compile_spirv=True,
        )
        self.assertTrue(image["shaders"])
        for shader in image["shaders"]:
            self.assertTrue(shader.get("spirv"), shader["kernel"])

    def test_two_worker_split_0_18_24(self):
        manifest = _synthetic_inkling2_manifest(layers=24)
        stage_a = lower_inkling2_to_stage_ir(manifest, first=0, last=18, context=2048)
        stage_b = lower_inkling2_to_stage_ir(manifest, first=18, last=24, context=2048)
        # Boundary at layer 18 carries 3 block streams + current stream = 4 * hidden
        self.assertEqual(stage_a["hidden"], 4 * 2304)
        self.assertEqual(stage_b["hidden"], 4 * 2304)
        self.assertNotIn("logits", stage_a)
        self.assertIn("logits", stage_b)


if __name__ == "__main__":
    unittest.main()
