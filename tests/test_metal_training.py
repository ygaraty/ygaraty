"""Parity tests for the native Apple Metal resident training executor."""

import unittest

import numpy as np

from ygaraty.backends.native.metal_training import (
    MetalTrainingExecutor,
    is_native_training_available,
)
from ygaraty.training.convnet_webgpu import ConvBatch, ConvNetRecipe
from ygaraty.training.coordinator import Assignment
from ygaraty.training.trainer import Trainer


@unittest.skipUnless(is_native_training_available(), "Requires Apple Metal or Linux Vulkan")
class MetalTrainingParityTests(unittest.TestCase):
    def _check_parity(self, optimizer_kind, *, steps=4, batch_size=4, tol=5e-5):
        rng = np.random.default_rng(2026)
        batches = [
            ConvBatch(
                rng.integers(0, 256, (batch_size, 1, 28, 28), dtype=np.uint8),
                rng.integers(0, 10, (batch_size,), dtype=np.int64),
            )
            for _ in range(steps)
        ]
        recipe = ConvNetRecipe(
            dict(
                in_channels=1,
                height=28,
                width=28,
                channels=[4, 8, 8],
                residual=True,
            ),
            optimizer_kind=optimizer_kind,
        )
        w0 = recipe.initial_weights(2026)
        mnames = recipe.moment_names()
        m0 = {
            k: {n: np.zeros_like(w0[n]) for n in mnames[k]}
            for k in ("m", "v")
        }
        plans = [recipe.compile(b, i + 1) for i, b in enumerate(batches)]

        ref_trainer = Trainer("w0", recipe)
        ref_res = ref_trainer.run_round(
            Assignment("r0", 0, "w0", steps, w0), batches
        )

        ex = MetalTrainingExecutor(mixed_precision=False)
        try:
            mw, mm, losses, stats = ex.run_round(plans, w0, m0)
        finally:
            ex.close()

        self.assertGreater(stats["gpu_tasks"], 0)
        for name, expected in ref_trainer.weights.items():
            np.testing.assert_allclose(mw[name], expected, rtol=tol, atol=tol)
        for a, b in zip(losses, ref_res.losses):
            self.assertAlmostEqual(a, b, delta=tol)

    def test_convnet_adam_parity(self):
        self._check_parity("adam", tol=5e-6)

    def test_convnet_muon_parity(self):
        self._check_parity("muon", tol=5e-5)

    def test_causal_transformer_metal_converges(self):
        from ygaraty.training.alpa_transformer import (
            CausalConfig,
            run_hybrid_diloco_metal_training,
        )

        corpus = (b"ygaraty distributed training on apple metal " * 40)
        cfg = CausalConfig(
            vocab=256, hidden=64, ffn_hidden=128, layers=2, heads=2, seq_len=16, lr=5e-3
        )
        res = run_hybrid_diloco_metal_training(
            cfg, corpus, num_islands=2, rounds=6, local_steps=4, seed=2026
        )
        self.assertLess(res["final_round_loss"], res["initial_round_loss"] - 0.5)
        self.assertGreater(res["gpu_tokens_per_sec"], 0.0)

    def test_mha_causal_fwd_bwd_parity(self):
        import math
        from ygaraty.compiler.tasks import Input, Task
        from ygaraty.training.transformer import StepPlan

        rng = np.random.default_rng(7)
        B, T, H, Dh = 2, 16, 4, 8
        D = H * Dh
        qkv = rng.standard_normal((B * T, 3 * D)) * 0.3
        dO = rng.standard_normal((B * T, D)) * 0.3
        scale = 1.0 / math.sqrt(Dh)

        q = qkv[:, :D].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        k = qkv[:, D : 2 * D].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        v = qkv[:, 2 * D :].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
        scores = np.where(mask, -1e9, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        out_ref = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(B * T, D)

        dO_h = dO.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        dv_ref = np.matmul(probs.transpose(0, 1, 3, 2), dO_h)
        dp = np.matmul(dO_h, v.transpose(0, 1, 3, 2))
        ds = probs * (dp - (probs * dp).sum(axis=-1, keepdims=True)) * scale
        dq_ref = np.matmul(ds, k)
        dk_ref = np.matmul(ds.transpose(0, 1, 3, 2), q)
        dqkv_ref = np.concatenate(
            [
                dq_ref.transpose(0, 2, 1, 3).reshape(B * T, D),
                dk_ref.transpose(0, 2, 1, 3).reshape(B * T, D),
                dv_ref.transpose(0, 2, 1, 3).reshape(B * T, D),
            ],
            axis=1,
        )

        tasks = [
            Task("o", "mha_causal_fwd", [Input("qkv")], (B * T, D), {"seq_len": T, "head_dim": Dh, "scale": scale}),
            Task("dqkv", "mha_causal_bwd", [Input("qkv"), Input("dO")], (B * T, 3 * D), {"seq_len": T, "head_dim": Dh, "scale": scale}),
            Task("z", "sum", [Input("o")], (1, 1)),
        ]
        plan = StepPlan(
            tasks, {"dO": dO}, {"qkv": "qkv"}, {"qkv": "dqkv", "m_o": "o"}, "z", 1, {"m": {"o": "m_o"}, "v": {}}
        )
        ex = MetalTrainingExecutor(mixed_precision=False)
        try:
            dqkv_gpu, out_m, _, _ = ex.run_round([plan], {"qkv": qkv}, {"m": {"o": np.zeros((B * T, D))}, "v": {}})
        finally:
            ex.close()
        np.testing.assert_allclose(out_m["m"]["o"], out_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dqkv_gpu["qkv"], dqkv_ref, rtol=1e-5, atol=1e-5)

    def test_compile_step_schedule_and_step_compiled(self):
        from tools.benchmark_transformer_updates import BatchedTransformerSpec, build_batched_step

        spec = BatchedTransformerSpec("Mini", 2, 64, 128, 2, 128, 2, 16)
        plan, weights, moments = build_batched_step(spec, seed=42)
        ex = MetalTrainingExecutor(mixed_precision=True)
        try:
            compiled = ex.compile_step_schedule(plan, weights, moments)
            loss1, dt1 = ex.step_compiled(compiled, 1)
            loss2, dt2 = ex.step_compiled(compiled, 2)
        finally:
            ex.close()
        self.assertGreater(dt1, 0.0)
        self.assertGreater(dt2, 0.0)
        self.assertLess(loss2, loss1)

    def test_compiled_token_injection_and_lan_diloco_loopback(self):
        import threading
        from ygaraty.training.lan_diloco_transformer import (
            TIERS,
            TransformerTierSpec,
            run_coordinator,
            run_worker_node,
        )

        # Register a tiny ephemeral spec for a fast (<1s) loopback DiLoCo test
        TIERS["_test_mini"] = TransformerTierSpec("Mini", 2, 64, 128, 2, 128, 2, 16, 5e-3)
        try:
            rng = np.random.default_rng(7)
            # Repeating structured pattern so loss drops sharply in 2 rounds
            pattern = np.arange(32, dtype=np.uint32)
            train_tokens = np.tile(pattern, 40)
            val_tokens = np.tile(pattern, 10)
            threads = []
            errs = []

            def on_listen(port):
                for _ in range(2):
                    def _w():
                        try:
                            run_worker_node("127.0.0.1", port, tier="_test_mini", local_steps=2, seed=7)
                        except Exception as exc:
                            errs.append(exc)
                    t = threading.Thread(target=_w, daemon=True)
                    t.start()
                    threads.append(t)

            res = run_coordinator(
                tier="_test_mini",
                num_workers=2,
                rounds=2,
                train_tokens=train_tokens,
                val_tokens=val_tokens,
                bind_host="127.0.0.1",
                port=0,
                seed=7,
                on_listen=on_listen,
            )
            for t in threads:
                t.join(15.0)
            self.assertEqual(errs, [])
            self.assertEqual(res["num_workers"], 2)
            self.assertLess(res["val_loss_end"], res["val_loss_start"])
        finally:
            TIERS.pop("_test_mini", None)

    def test_three_stage_1f1b_transformer_matches_single_gpu_exact(self):
        import threading
        from ygaraty.training.collectives import P2PChannel
        from ygaraty.training.lan_1f1b_transformer import PIPELINE_SPECS, run_pipeline_stage

        spec = PIPELINE_SPECS["mini"]
        tokens = np.tile(np.arange(64, dtype=np.uint32), 20)
        ref = run_pipeline_stage(
            spec=spec, stage_id=0, num_stages=1, steps=3, tokens=tokens,
            prev_chan=None, next_chan=None, seed=42, mixed_precision=False,
        )

        p01, p12 = 19830, 19831
        out = {}
        errs = []

        def run_s(sid):
            cdict = {}
            def op():
                if sid > 0:
                    cdict["p"] = P2PChannel.connect("127.0.0.1", p01 if sid == 1 else p12)
            def on():
                if sid < 2:
                    cdict["n"] = P2PChannel.listen_accept("127.0.0.1", p01 if sid == 0 else p12)
            t1, t2 = threading.Thread(target=op), threading.Thread(target=on)
            t1.start(); t2.start(); t1.join(); t2.join()
            try:
                out[sid] = run_pipeline_stage(
                    spec=spec, stage_id=sid, num_stages=3, steps=3, tokens=tokens,
                    prev_chan=cdict.get("p"), next_chan=cdict.get("n"), seed=42, mixed_precision=False,
                )
            except Exception as exc:
                errs.append(exc)
            finally:
                for c in cdict.values():
                    c.close()

        ts = [threading.Thread(target=run_s, args=(i,)) for i in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30.0)
        self.assertEqual(errs, [])
        self.assertEqual([out[i]["peak_inflight_microbatches"] for i in range(3)], [3, 2, 1])
        for a, b in zip(ref["losses"], out[2]["losses"]):
            self.assertAlmostEqual(a, b, delta=1e-4)

    def test_alpa_uneven_layer_split_and_long_context_mha(self):
        import math
        from ygaraty.compiler.tasks import Input, Task
        from ygaraty.training.lan_1f1b_transformer import partition_layers
        from ygaraty.training.transformer import StepPlan

        ranges = partition_layers(21, 3, stage_capacities=[3.1, 1.6, 1.0])
        self.assertEqual([b - a for a, b in ranges], [11, 6, 4])
        self.assertEqual(ranges[-1][1], 21)

        # Verify T=512 causal MHA (exercises T > 256 path in row_fast_f32)
        rng = np.random.default_rng(19)
        B, T, H, Dh = 1, 512, 2, 64
        D = H * Dh
        qkv = rng.standard_normal((B * T, 3 * D)) * 0.2
        dO = rng.standard_normal((B * T, D)) * 0.2
        scale = 1.0 / math.sqrt(Dh)
        q = qkv[:, :D].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        k = qkv[:, D : 2 * D].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        v = qkv[:, 2 * D :].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, np.matmul(q, k.transpose(0, 1, 3, 2)) * scale)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        out_ref = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(B * T, D)

        tasks = [
            Task("o", "mha_causal_fwd", [Input("qkv")], (B * T, D), {"seq_len": T, "head_dim": Dh, "scale": scale}),
            Task("dqkv", "mha_causal_bwd", [Input("qkv"), Input("dO")], (B * T, 3 * D), {"seq_len": T, "head_dim": Dh, "scale": scale}),
            Task("z", "sum", [Input("o")], (1, 1)),
        ]
        plan = StepPlan(tasks, {"dO": dO}, {"qkv": "qkv"}, {"qkv": "dqkv", "m_o": "o"}, "z", 1, {"m": {"o": "m_o"}, "v": {}})
        ex = MetalTrainingExecutor(mixed_precision=False)
        try:
            _, out_m, _, _ = ex.run_round([plan], {"qkv": qkv}, {"m": {"o": np.zeros((B * T, D))}, "v": {}})
        finally:
            ex.close()
        np.testing.assert_allclose(out_m["m"]["o"], out_ref, rtol=1e-5, atol=1e-5)

    def test_cli_train_plan_and_pipeline_subcommands(self):
        import io
        import json
        from contextlib import redirect_stdout
        from ygaraty.cli import main as cli_main

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["train", "plan", "--spec", "300m", "--stage-capacities", "3.1,1.6,1.0"])
        self.assertEqual(rc, 0)
        plan_out = json.loads(buf.getvalue())
        self.assertEqual(plan_out["capacity_layer_split"], [13, 7, 4])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["train", "pipeline", "--spec", "mini", "--stage", "0", "--num-stages", "1", "--steps", "2", "--synthetic"])
        self.assertEqual(rc2, 0)
        pipe_out = json.loads(buf2.getvalue())
        self.assertEqual(len(pipe_out["losses"]), 2)
        self.assertLess(pipe_out["losses"][1], pipe_out["losses"][0])

    def test_adamw_dropout_ignore_index_and_checkpoint_roundtrip(self):
        import tempfile
        from pathlib import Path
        from ygaraty.training.lan_diloco_transformer import (
            TransformerTierSpec,
            build_transformer_step_plan,
            inv_sqrt_lr,
            load_checkpoint,
            save_checkpoint,
        )

        spec = TransformerTierSpec(
            "MiniReg", 2, 64, 128, 2, 128, 2, 16, 2e-3,
            label_smoothing=0.1, weight_decay=0.01, dropout=0.2, warmup_steps=4,
        )
        plan, weights, moments = build_transformer_step_plan(spec, seed=11)
        ex = MetalTrainingExecutor(mixed_precision=False)
        try:
            compiled = ex.compile_step_schedule(plan, weights, moments)
            inp = np.tile(np.arange(16, dtype=np.uint32), 2)
            tgt = np.tile(np.arange(1, 17, dtype=np.uint32), 2)
            # Mask out first half of each sequence with ignore_index
            tgt.reshape(2, 16)[:, :8] = 0xFFFFFFFF
            ex.set_compiled_tokens(compiled, inp, tgt)
            ex.set_compiled_lr(compiled, inv_sqrt_lr(1, spec.lr, spec.warmup_steps))
            ex.set_compiled_dropout(compiled, seed=101, training=True)
            loss1, _ = ex.step_compiled(compiled, 1)
            # Verify dynamic count was updated to 16 (half of 32 masked)
            for idx, _ in compiled["ce_op_indices"]:
                self.assertEqual(compiled["c_ops"][idx].u.point.count, 16)
            ex.set_compiled_lr(compiled, inv_sqrt_lr(2, spec.lr, spec.warmup_steps))
            ex.set_compiled_dropout(compiled, seed=102, training=True)
            loss2, _ = ex.step_compiled(compiled, 2)
            self.assertTrue(np.isfinite(loss1) and np.isfinite(loss2))
            eval_loss = ex.eval_compiled_loss(compiled, inp, tgt)
            self.assertTrue(np.isfinite(eval_loss))
            w_after = ex.read_compiled_weights(compiled)
        finally:
            ex.close()

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt.npz"
            save_checkpoint(p, w_after, moments["m"], round_num=3, total_steps=20, val_loss=eval_loss)
            w_loaded, v_loaded, meta = load_checkpoint(p)
            self.assertEqual(meta["round_num"], 3)
            self.assertEqual(meta["total_steps"], 20)
            for k, arr in w_after.items():
                np.testing.assert_array_equal(w_loaded[k], arr)
            self.assertEqual(set(v_loaded), set(moments["m"]))

    def test_cross_attention_parity_and_encdec_clip_norm(self):
        import math
        from ygaraty.compiler.tasks import Input, Task
        from ygaraty.training.lan_diloco_transformer import (
            TransformerTierSpec,
            build_encdec_step_plan,
        )
        from ygaraty.training.transformer import StepPlan

        # 1. Exact float64 NumPy parity for mha_cross_fwd, mha_cross_bwd_q, mha_cross_bwd_kv with PAD=0 key masking
        rng = np.random.default_rng(42)
        B, Tq, Tkv, H, Dh = 2, 12, 16, 2, 32
        D = H * Dh
        scale = 1.0 / math.sqrt(Dh)
        Q = rng.standard_normal((B * Tq, D)).astype(np.float32) * 0.3
        KV = rng.standard_normal((B * Tkv, 2 * D)).astype(np.float32) * 0.3
        dO = rng.standard_normal((B * Tq, D)).astype(np.float32) * 0.3
        src_ids = np.ones((B, Tkv), dtype=np.uint32)
        src_ids[0, 10:] = 0  # PAD tail in sample 0
        src_ids[1, 13:] = 0  # PAD tail in sample 1
        src_flat = src_ids.ravel()

        q64 = Q.astype(np.float64).reshape(B, Tq, H, Dh).transpose(0, 2, 1, 3)
        k64 = KV[:, :D].astype(np.float64).reshape(B, Tkv, H, Dh).transpose(0, 2, 1, 3)
        v64 = KV[:, D:].astype(np.float64).reshape(B, Tkv, H, Dh).transpose(0, 2, 1, 3)
        do64 = dO.astype(np.float64).reshape(B, Tq, H, Dh).transpose(0, 2, 1, 3)
        k_pad = (src_ids == 0)[:, None, None, :]
        k_pad[:, :, :, 0] = False
        scores = np.where(k_pad, -1e9, np.matmul(q64, k64.transpose(0, 1, 3, 2)) * scale)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = np.where(k_pad, 0.0, probs)
        probs /= probs.sum(axis=-1, keepdims=True)
        out_ref = np.matmul(probs, v64).transpose(0, 2, 1, 3).reshape(B * Tq, D)
        dp = np.matmul(do64, v64.transpose(0, 1, 3, 2))
        d_mean = (probs * dp).sum(axis=-1, keepdims=True)
        ds = probs * (dp - d_mean) * scale
        dq_ref = np.matmul(ds, k64).transpose(0, 2, 1, 3).reshape(B * Tq, D)
        dk_ref = np.matmul(ds.transpose(0, 1, 3, 2), q64).transpose(0, 2, 1, 3).reshape(B * Tkv, D)
        dv_ref = np.matmul(probs.transpose(0, 1, 3, 2), do64).transpose(0, 2, 1, 3).reshape(B * Tkv, D)
        dkv_ref = np.concatenate([dk_ref, dv_ref], axis=1)

        attrs = {"seq_len": Tq, "kv_seq_len": Tkv, "head_dim": Dh, "scale": scale, "src_ids": src_flat.tolist()}
        tasks = [
            Task("o", "mha_cross_fwd", [Input("q"), Input("kv")], (B * Tq, D), attrs),
            Task("dq", "mha_cross_bwd_q", [Input("q"), Input("kv"), Input("dO")], (B * Tq, D), attrs),
            Task("dkv", "mha_cross_bwd_kv", [Input("q"), Input("kv"), Input("dO")], (B * Tkv, 2 * D), attrs),
            Task("z", "sum", [Input("o")], (1, 1)),
        ]
        plan = StepPlan(
            tasks,
            {"dO": dO},
            {"q": "q", "kv": "kv"},
            {"q": "dq", "kv": "dkv", "m_o": "o"},
            "z",
            1,
            {"m": {"o": "m_o"}, "v": {}},
        )
        ex = MetalTrainingExecutor(mixed_precision=False)
        try:
            out_w, out_m, _, _ = ex.run_round([plan], {"q": Q, "kv": KV}, {"m": {"o": np.zeros((B * Tq, D))}, "v": {}})
        finally:
            ex.close()
        np.testing.assert_allclose(out_m["m"]["o"], out_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out_w["q"], dq_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out_w["kv"], dkv_ref, rtol=1e-5, atol=1e-5)

        # 2. Encoder-Decoder Transformer with tied embeddings + global L2 clip_norm=1.0
        spec = TransformerTierSpec(
            "MiniEncDec", 2, 64, 128, 2, 128, 2, 16, 3e-3,
            label_smoothing=0.1, weight_decay=0.01, dropout=0.1, warmup_steps=2,
            clip_norm=1.0, enc_layers=2, src_seq_len=12,
        )
        ed_plan, ed_w, ed_m = build_encdec_step_plan(spec, seed=17)
        ex2 = MetalTrainingExecutor(mixed_precision=False)
        try:
            compiled = ex2.compile_step_schedule(ed_plan, ed_w, ed_m)
            src = np.tile(np.array([1, 5, 6, 7, 8, 9, 2, 0, 0, 0, 0, 0], dtype=np.uint32), 2)
            dec_in = np.tile(np.array([1, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint32), 2)
            tgt = np.tile(np.array([10, 11, 12, 13, 14, 15, 2, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF], dtype=np.uint32), 2)
            ex2.set_compiled_tokens(compiled, dec_in, tgt, src_ids=src)
            losses = []
            for step in range(1, 6):
                ex2.set_compiled_dropout(compiled, seed=500 + step, training=True)
                loss, _ = ex2.step_compiled(compiled, step)
                losses.append(loss)
            self.assertTrue(all(np.isfinite(x) for x in losses))
            self.assertLess(losses[-1], losses[0])
            ev = ex2.eval_compiled_loss(compiled, dec_in, tgt, src_ids=src)
            self.assertTrue(np.isfinite(ev))
        finally:
            ex2.close()

    def test_length_bucket_switching_cosine_lr_and_swa(self):
        import tempfile
        from pathlib import Path
        from ygaraty.training.lan_diloco_transformer import (
            TransformerTierSpec,
            average_checkpoints,
            build_encdec_step_plan,
            cosine_lr,
            save_checkpoint,
            sinusoidal_pos_encoding,
        )

        # 1. Verify cosine_lr warmup + decay + floor
        self.assertAlmostEqual(cosine_lr(5, 1e-3, 10, 100, 0.1), 5e-4, places=7)
        self.assertAlmostEqual(cosine_lr(10, 1e-3, 10, 100, 0.1), 1e-3, places=7)
        self.assertAlmostEqual(cosine_lr(55, 1e-3, 10, 100, 0.1), 5.5e-4, places=7)
        self.assertAlmostEqual(cosine_lr(100, 1e-3, 10, 100, 0.1), 1e-4, places=7)
        self.assertAlmostEqual(cosine_lr(150, 1e-3, 10, 100, 0.1), 1e-4, places=7)

        # 2. Verify zero-VRAM set_compiled_bucket matches standalone compiled (B=4, T=8) schedule exactly!
        spec_base = TransformerTierSpec(
            "MiniBkt", 2, 64, 128, 2, 128, 2, 16, 2e-3,
            label_smoothing=0.1, weight_decay=0.01, dropout=0.0,
            clip_norm=1.0, enc_layers=2, src_seq_len=16,
            lr_schedule="cosine", warmup_steps=2, total_steps=10,
        )
        spec_short = TransformerTierSpec(
            "MiniBktShort", 2, 64, 128, 2, 128, 4, 8, 2e-3,
            label_smoothing=0.1, weight_decay=0.01, dropout=0.0,
            clip_norm=1.0, enc_layers=2, src_seq_len=8,
            lr_schedule="cosine", warmup_steps=2, total_steps=10,
        )
        plan_b, w_b, m_b = build_encdec_step_plan(spec_base, seed=29)
        plan_s, w_s, m_s = build_encdec_step_plan(spec_short, seed=29)

        rng = np.random.default_rng(77)
        src = rng.integers(4, 120, size=(4, 8), dtype=np.uint32)
        src[:, 6:] = 0
        dec_in = rng.integers(4, 120, size=(4, 8), dtype=np.uint32)
        tgt = rng.integers(4, 120, size=(4, 8), dtype=np.uint32)
        tgt[:, 6:] = 0xFFFFFFFF

        ex1 = MetalTrainingExecutor(mixed_precision=False)
        ex2 = MetalTrainingExecutor(mixed_precision=False)
        try:
            comp_b = ex1.compile_step_schedule(plan_b, w_b, m_b)
            comp_s = ex2.compile_step_schedule(plan_s, w_s, m_s)
            pe8 = np.tile(sinusoidal_pos_encoding(8, 64), (4, 1))
            ex1.set_compiled_bucket(comp_b, 8, 8, enc_pos=pe8, dec_pos=pe8)
            ex1.set_compiled_tokens(comp_b, dec_in.ravel(), tgt.ravel(), src_ids=src.ravel())
            ex2.set_compiled_tokens(comp_s, dec_in.ravel(), tgt.ravel(), src_ids=src.ravel())
            loss_b, _ = ex1.step_compiled(comp_b, 1)
            loss_s, _ = ex2.step_compiled(comp_s, 1)
            self.assertAlmostEqual(loss_b, loss_s, places=5)
            wb_after = ex1.read_compiled_weights(comp_b)
            ws_after = ex2.read_compiled_weights(comp_s)
            for k in wb_after:
                np.testing.assert_allclose(wb_after[k], ws_after[k], rtol=1e-5, atol=1e-5)
        finally:
            ex1.close()
            ex2.close()

        # 3. Verify average_checkpoints (SWA)
        with tempfile.TemporaryDirectory() as td:
            p1, p2, pout = Path(td) / "c1.npz", Path(td) / "c2.npz", Path(td) / "swa.npz"
            save_checkpoint(p1, {"w": np.ones((2, 2), dtype=np.float32)}, {"w": np.zeros((2, 2), dtype=np.float32)}, round_num=1, total_steps=10)
            save_checkpoint(p2, {"w": np.full((2, 2), 3.0, dtype=np.float32)}, {"w": np.zeros((2, 2), dtype=np.float32)}, round_num=2, total_steps=20)
            avg = average_checkpoints([p1, p2], pout)
            np.testing.assert_allclose(avg["w"], np.full((2, 2), 2.0, dtype=np.float32))
            self.assertTrue(pout.is_file())


if __name__ == "__main__":
    unittest.main()
