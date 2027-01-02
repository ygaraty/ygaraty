"""Tests for Grouped-Query Attention (GQA / MQA) and post-projection RoPE across all backends."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np

from ygaraty.backends.native.training.executor import (
    NativeTrainingExecutor,
    is_native_training_available,
)
from ygaraty.compiler.graph.declarative import lower_shape_tape_to_step_plan
from ygaraty.compiler.graph.shapes import ShapeTape
from ygaraty.runtime.kernels import execute as evaluate_task
from ygaraty.spec import (
    CausalMHA,
    CrossEntropy,
    CrossMHA,
    Embedding,
    Input,
    Linear,
    ModelSpec,
    RMSNorm,
    Residual,
)
from ygaraty.training.lan_1f1b_transformer import (
    open_pipeline_channels_rendezvous,
    run_recipe_pipeline_stage,
)
from ygaraty.training.lan_diloco_transformer import (
    load_recipe_training_data,
    run_coordinator,
    run_worker_node,
)
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


def _naive_gqa_causal(q, k_kv, v_kv, scale):
    """Independent NumPy reference for causal GQA forward + backward."""
    B, H, T, Dh = q.shape
    H_kv = k_kv.shape[1]
    group = H // H_kv
    k = np.repeat(k_kv, group, axis=1)
    v = np.repeat(v_kv, group, axis=1)
    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask[None, None], -1e30, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    out = np.matmul(probs, v)
    return out, probs


def _naive_gqa_causal_bwd(q, k_kv, v_kv, d_out, scale):
    B, H, T, Dh = q.shape
    H_kv = k_kv.shape[1]
    group = H // H_kv
    k = np.repeat(k_kv, group, axis=1)
    v = np.repeat(v_kv, group, axis=1)
    _, probs = _naive_gqa_causal(q, k_kv, v_kv, scale)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    dv = np.matmul(probs.transpose(0, 1, 3, 2), d_out)
    dp = np.matmul(d_out, v.transpose(0, 1, 3, 2))
    ds = probs * (dp - (probs * dp).sum(axis=-1, keepdims=True)) * scale
    ds = np.where(mask[None, None], 0.0, ds)
    dq = np.matmul(ds, k)
    dk = np.matmul(ds.transpose(0, 1, 3, 2), q)
    dk_kv = dk.reshape(B, H_kv, group, T, Dh).sum(axis=2)
    dv_kv = dv.reshape(B, H_kv, group, T, Dh).sum(axis=2)
    return dq, dk_kv, dv_kv


class GQAAttentionTests(unittest.TestCase):
    def test_validation_rejects_indivisible_kv_heads(self):
        with self.assertRaises(ValueError):
            CausalMHA(heads=8, kv_heads=3)
        with self.assertRaises(ValueError):
            CrossMHA(heads=6, kv_heads=4, kv="enc")
        t = ShapeTape()
        qkv = t.declare("qkv", (8, 32), dict(kind="zeros"))
        with self.assertRaises(ValueError):
            t.mha_causal(qkv, seq_len=4, head_dim=4, kv_heads=3)

    def test_cpu_kernel_exact_parity_and_finite_diff_causal_and_cross_gqa(self):
        rng = np.random.default_rng(123)
        for heads, kv_heads, dh in ((4, 4, 8), (8, 2, 8), (4, 1, 6)):
            with self.subTest(heads=heads, kv_heads=kv_heads, dh=dh):
                B, T = 2, 7
                D = heads * dh
                D_kv = kv_heads * dh
                scale = 1.0 / np.sqrt(dh)
                q = rng.normal(0.0, 0.4, (B, heads, T, dh))
                k_kv = rng.normal(0.0, 0.4, (B, kv_heads, T, dh))
                v_kv = rng.normal(0.0, 0.4, (B, kv_heads, T, dh))
                qkv = np.concatenate(
                    [
                        q.transpose(0, 2, 1, 3).reshape(B * T, D),
                        k_kv.transpose(0, 2, 1, 3).reshape(B * T, D_kv),
                        v_kv.transpose(0, 2, 1, 3).reshape(B * T, D_kv),
                    ],
                    axis=1,
                )
                attrs = {"seq_len": T, "head_dim": dh, "kv_heads": kv_heads, "scale": scale}
                out_k = evaluate_task("mha_causal_fwd", [qkv], attrs)
                ref_out, _ = _naive_gqa_causal(q, k_kv, v_kv, scale)
                np.testing.assert_allclose(
                    out_k, ref_out.transpose(0, 2, 1, 3).reshape(B * T, D), rtol=1e-12, atol=1e-12
                )

                d_out = rng.normal(0.0, 0.3, (B, heads, T, dh))
                d_out_flat = d_out.transpose(0, 2, 1, 3).reshape(B * T, D)
                dqkv_k = evaluate_task("mha_causal_bwd", [qkv, d_out_flat], attrs)
                dq_r, dk_r, dv_r = _naive_gqa_causal_bwd(q, k_kv, v_kv, d_out, scale)
                ref_dqkv = np.concatenate(
                    [
                        dq_r.transpose(0, 2, 1, 3).reshape(B * T, D),
                        dk_r.transpose(0, 2, 1, 3).reshape(B * T, D_kv),
                        dv_r.transpose(0, 2, 1, 3).reshape(B * T, D_kv),
                    ],
                    axis=1,
                )
                np.testing.assert_allclose(dqkv_k, ref_dqkv, rtol=1e-12, atol=1e-12)

                # Finite-difference check on sampled entries across Q, K, and V
                eps = 1e-6
                for idx in [(1, 0), (3, D + 1), (5, D + D_kv + dh - 1)]:
                    qkv_p = qkv.copy()
                    qkv_m = qkv.copy()
                    qkv_p[idx] += eps
                    qkv_m[idx] -= eps
                    lp = float(np.sum(evaluate_task("mha_causal_fwd", [qkv_p], attrs) * d_out_flat))
                    lm = float(np.sum(evaluate_task("mha_causal_fwd", [qkv_m], attrs) * d_out_flat))
                    self.assertAlmostEqual(dqkv_k[idx], (lp - lm) / (2 * eps), places=5)

        # Cross-attention GQA with finite-difference check + src_ids padding mask
        B, Tq, S, heads, kv_heads, dh = 2, 5, 6, 8, 2, 8
        D, D_kv = heads * dh, kv_heads * dh
        scale = 1.0 / np.sqrt(dh)
        q_in = rng.normal(0.0, 0.3, (B * Tq, D))
        kv_in = rng.normal(0.0, 0.3, (B * S, 2 * D_kv))
        d_out = rng.normal(0.0, 0.3, (B * Tq, D))
        src_ids = [1, 2, 3, 4, 0, 0, 5, 6, 7, 0, 0, 0]
        attrs = {
            "seq_len": Tq,
            "src_seq_len": S,
            "head_dim": dh,
            "kv_heads": kv_heads,
            "scale": scale,
            "src_ids": src_ids,
        }
        dq = evaluate_task("mha_cross_bwd_q", [q_in, kv_in, d_out], attrs)
        dkv = evaluate_task("mha_cross_bwd_kv", [q_in, kv_in, d_out], attrs)
        eps = 1e-6
        for idx in [(0, 2), (4, D - 1)]:
            qp, qm = q_in.copy(), q_in.copy()
            qp[idx] += eps
            qm[idx] -= eps
            lp = float(np.sum(evaluate_task("mha_cross_fwd", [qp, kv_in], attrs) * d_out))
            lm = float(np.sum(evaluate_task("mha_cross_fwd", [qm, kv_in], attrs) * d_out))
            self.assertAlmostEqual(dq[idx], (lp - lm) / (2 * eps), places=5)
        for idx in [(1, 1), (1, D_kv + 3), (4, 0)]:  # idx (4, 0) is PAD -> must be 0
            kp, km = kv_in.copy(), kv_in.copy()
            kp[idx] += eps
            km[idx] -= eps
            lp = float(np.sum(evaluate_task("mha_cross_fwd", [q_in, kp], attrs) * d_out))
            lm = float(np.sum(evaluate_task("mha_cross_fwd", [q_in, km], attrs) * d_out))
            self.assertAlmostEqual(dkv[idx], (lp - lm) / (2 * eps), places=5)
        np.testing.assert_allclose(dkv[4], 0.0, atol=1e-12)

    def test_native_gpu_gqa_parity_row_fast_point_fallback_and_cross(self):
        if not is_native_training_available():
            self.skipTest("Native GPU runtime not available")
        try:
            ex = NativeTrainingExecutor(mixed_precision=False)
        except Exception as exc:
            self.skipTest(f"Native GPU context unavailable: {exc}")
        try:
            specs = [
                # 1. Fused wqkv GQA (Dh=8 -> row_fast_f32 fast path)
                ModelSpec(
                    name="gqa-fused-fast",
                    inputs={
                        "tokens": Input((2, 12), dtype="int32"),
                        "targets": Input((2, 12), dtype="int32"),
                    },
                    layers=[
                        Embedding(vocab=32, dim=64, input="tokens", name="tok_emb"),
                        Residual([RMSNorm(name="n1"), CausalMHA(heads=8, kv_heads=2, name="attn")]),
                        RMSNorm(name="nf"),
                        Linear(32, bias=False, tie="tok_emb", name="lm_head"),
                    ],
                    loss=CrossEntropy(targets="targets"),
                ),
                # 2. Post-projection RoPE GQA (Llama-3 / Qwen3 style, Dh=8 -> row_fast_f32)
                ModelSpec(
                    name="gqa-post-rope",
                    inputs={
                        "tokens": Input((2, 12), dtype="int32"),
                        "targets": Input((2, 12), dtype="int32"),
                    },
                    layers=[
                        Embedding(vocab=32, dim=64, input="tokens", name="tok_emb"),
                        Residual(
                            [
                                RMSNorm(name="n1"),
                                CausalMHA(heads=8, kv_heads=2, rope_theta=500000.0, name="attn"),
                            ]
                        ),
                        RMSNorm(name="nf"),
                        Linear(32, bias=False, name="lm_head"),
                    ],
                    loss=CrossEntropy(targets="targets"),
                ),
                # 3. Dh=128 (Llama-3 / Qwen3 head dim -> row_fast_f32 2x64 lane fast path!)
                ModelSpec(
                    name="gqa-row-fast-dh128",
                    inputs={
                        "tokens": Input((1, 16), dtype="int32"),
                        "targets": Input((1, 16), dtype="int32"),
                    },
                    layers=[
                        Embedding(vocab=16, dim=512, input="tokens", name="tok_emb"),
                        Residual(
                            [
                                RMSNorm(name="n1"),
                                CausalMHA(heads=4, kv_heads=2, rope_theta=500000.0, name="attn"),
                            ]
                        ),
                        RMSNorm(name="nf"),
                        Linear(16, bias=False, name="lm_head"),
                    ],
                    loss=CrossEntropy(targets="targets"),
                ),
                # 4. Dh=144 (> 128 -> exercises point_f32 GQA fallback path directly on GPU!)
                ModelSpec(
                    name="gqa-point-fallback-dh144",
                    inputs={
                        "tokens": Input((1, 8), dtype="int32"),
                        "targets": Input((1, 8), dtype="int32"),
                    },
                    layers=[
                        Embedding(vocab=16, dim=288, input="tokens", name="tok_emb"),
                        Residual([RMSNorm(name="n1"), CausalMHA(heads=2, kv_heads=1, name="attn")]),
                        RMSNorm(name="nf"),
                        Linear(16, bias=False, name="lm_head"),
                    ],
                    loss=CrossEntropy(targets="targets"),
                ),
                # 5. Cross-attention GQA (Encoder-Decoder, heads=8, kv_heads=2)
                ModelSpec(
                    name="gqa-cross-encdec",
                    inputs={
                        "src_tokens": Input((2, 10), dtype="int32"),
                        "tgt_tokens": Input((2, 8), dtype="int32"),
                        "targets": Input((2, 8), dtype="int32"),
                    },
                    layers=[
                        Embedding(vocab=32, dim=64, input="src_tokens", name="tok_emb", wire_out="enc"),
                        Embedding(vocab=32, dim=64, input="tgt_tokens", tie="tok_emb"),
                        Residual([RMSNorm(name="dn1"), CausalMHA(heads=8, kv_heads=2, name="self_attn")]),
                        Residual([RMSNorm(name="dn2"), CrossMHA(heads=8, kv_heads=2, kv="enc", name="xattn")]),
                        RMSNorm(name="dnf"),
                        Linear(32, bias=False, tie="tok_emb", name="lm_head"),
                    ],
                    loss=CrossEntropy(targets="targets"),
                ),
                # 6. Cross-attention GQA with Dh=128 (row_fast_f32 2x64 lane cross path)
                ModelSpec(
                    name="gqa-cross-dh128",
                    inputs={
                        "src_tokens": Input((1, 10), dtype="int32"),
                        "tgt_tokens": Input((1, 8), dtype="int32"),
                        "targets": Input((1, 8), dtype="int32"),
                    },
                    layers=[
                        Embedding(vocab=16, dim=256, input="src_tokens", name="tok_emb", wire_out="enc"),
                        Embedding(vocab=16, dim=256, input="tgt_tokens", tie="tok_emb"),
                        Residual([RMSNorm(name="dn1"), CrossMHA(heads=2, kv_heads=1, kv="enc", name="xattn")]),
                        RMSNorm(name="dnf"),
                        Linear(16, bias=False, name="lm_head"),
                    ],
                    loss=CrossEntropy(targets="targets"),
                ),
            ]
            from ygaraty.backends.native.training.executor import CpuStepScheduleExecutor

            cpu_ex = CpuStepScheduleExecutor()
            rng = np.random.default_rng(77)
            for spec in specs:
                with self.subTest(model=spec.name):
                    compiled = spec.compile(backward=True)
                    plan, weights, moments = lower_shape_tape_to_step_plan(compiled, seed=2026)
                    # Build deterministic batch matching recipe inputs
                    batch: dict[str, np.ndarray] = {}
                    for k, meta in compiled.inputs.items():
                        b, t = meta["shape"]
                        v = compiled.summary["input_vocabs"].get(k, compiled.summary["target_classes"].get(k, 16))
                        batch[k] = rng.integers(1, v, size=b * t, dtype=np.int64)

                    gpu_sched = ex.compile_step_schedule(plan, weights, moments)
                    cpu_sched = cpu_ex.compile_step_schedule(plan, weights, moments)
                    gpu_losses, cpu_losses = [], []
                    for step_idx in (1, 2):
                        ex.set_compiled_batch(gpu_sched, batch)
                        cpu_ex.set_compiled_batch(cpu_sched, batch)
                        gl, _ = ex.step_compiled(gpu_sched, step_idx)
                        cl, _ = cpu_ex.step_compiled(cpu_sched, step_idx)
                        gpu_losses.append(gl)
                        cpu_losses.append(cl)
                    np.testing.assert_allclose(gpu_losses, cpu_losses, rtol=1e-4, atol=1e-4)
                    gw = ex.read_compiled_weights(gpu_sched)
                    cw = cpu_ex.read_compiled_weights(cpu_sched)
                    for k in cw:
                        np.testing.assert_allclose(gw[k], cw[k], rtol=5e-4, atol=5e-4)
        finally:
            ex.close()

    def test_llama3_gqa_recipe_runs_1f1b_pipeline_diloco_and_js_webgpu_admission(self):
        recipe_path = RECIPES_DIR / "llama3_gqa_tiny.py"
        loaded = load_recipe_file(recipe_path)
        compiled = loaded.to_shape_tape(backward=False)
        self.assertEqual(compiled.summary["heads"], 8)
        self.assertEqual(compiled.summary["kv_heads"], 2)

        bundle = loaded.to_diloco_bundle()
        data_bundle = load_recipe_training_data(bundle, synthetic=True, seed=2026)

        # 1. Exact 3-stage 1F1B vs 1-stage parity on llama3_gqa_tiny.py (post-RoPE + GQA + tied tok_emb + Muon)
        import socket
        import threading

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            r_port = int(s.getsockname()[1])

        ref = run_recipe_pipeline_stage(
            compiled=loaded.to_shape_tape(backward=False),
            recipe_bundle=bundle,
            stage_id=0,
            num_stages=1,
            steps=2,
            num_microbatches=4,
            data_bundle=data_bundle,
            prev_chan=None,
            next_chan=None,
            seed=2026,
            mixed_precision=False,
            backend="cpu",
            return_weights=True,
        )
        pipe_res: list[dict | None] = [None, None, None]
        errs: list[Exception] = []

        def _stage(sid: int):
            p_ch = n_ch = t_ch = None
            try:
                p_ch, n_ch, _, t_ch = open_pipeline_channels_rendezvous(
                    stage_id=sid,
                    num_stages=3,
                    rendezvous_host="127.0.0.1",
                    rendezvous_port=r_port,
                    advertise_host="127.0.0.1",
                    timeout=15.0,
                    include_tied_shortcut=True,
                )
                pipe_res[sid] = run_recipe_pipeline_stage(
                    compiled=loaded.to_shape_tape(backward=False),
                    recipe_bundle=bundle,
                    stage_id=sid,
                    num_stages=3,
                    steps=2,
                    num_microbatches=4,
                    data_bundle=data_bundle,
                    prev_chan=p_ch,
                    next_chan=n_ch,
                    tied_chan=t_ch,
                    tied_shortcut_enabled=True,
                    seed=2026,
                    mixed_precision=False,
                    backend="cpu",
                    return_weights=True,
                )
            except Exception as exc:
                errs.append(exc)
            finally:
                for ch in (p_ch, n_ch, t_ch):
                    if ch is not None:
                        ch.close()

        threads = [threading.Thread(target=_stage, args=(s,), daemon=True) for s in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30.0)
        if errs:
            raise errs[0]
        np.testing.assert_allclose(pipe_res[2]["losses"], ref["losses"], rtol=1e-4, atol=1e-4)

        # 2. Raw-TCP 2-worker DiLoCo on llama3_gqa_tiny.py
        ready = threading.Event()
        port_box = [0]
        coord_out: dict = {}

        def _coord():
            coord_out.update(
                run_coordinator(
                    num_workers=2,
                    rounds=2,
                    bind_host="127.0.0.1",
                    port=0,
                    seed=2026,
                    wire_dtype="f32le",
                    recipe_bundle=bundle,
                    backend="cpu",
                    on_listen=lambda p: (port_box.__setitem__(0, p), ready.set()),
                )
            )

        ct = threading.Thread(target=_coord, daemon=True)
        ct.start()
        self.assertTrue(ready.wait(10.0))
        wt = [
            threading.Thread(
                target=run_worker_node,
                args=("127.0.0.1", port_box[0]),
                kwargs=dict(local_steps=2, seed=2026, wire_dtype="f32le", recipe_bundle=bundle, backend="cpu"),
                daemon=True,
            )
            for _ in range(2)
        ]
        for t in wt:
            t.start()
        for t in wt:
            t.join(30.0)
        ct.join(30.0)
        self.assertEqual(coord_out["rounds"], 2)
        self.assertTrue(np.isfinite(coord_out["val_loss_end"]))

        # 3. Verify JS sdk_cpu.mjs & WebGPU supportsF32ResidentTraining admit and match Python on GQA
        plan, weights, moments = lower_shape_tape_to_step_plan(
            loaded.to_shape_tape(backward=True), seed=2026
        )
        from ygaraty.backends.native.training.executor import CpuStepScheduleExecutor

        cpu_ex = CpuStepScheduleExecutor()
        cpu_sched = cpu_ex.compile_step_schedule(plan, weights, moments)
        py_loss, _ = cpu_ex.step_compiled(cpu_sched, 1)
        plan_dict = {
            "tasks": [t.describe() for t in plan.tasks],
            "constants": {
                k: {"shape": list(a.shape), "data": np.asarray(a, dtype=np.float64).ravel().tolist()}
                for k, a in plan.constants.items()
            },
            "parameters": dict(plan.parameters),
            "updates": dict(plan.updates),
            "loss": plan.loss,
            "state_parameters": plan.state_parameters,
        }
        plan_json = json.dumps(
            {
                "plan": plan_dict,
                "weights": {k: {"shape": list(v.shape), "data": v.ravel().tolist()} for k, v in weights.items()},
                "moments": {
                    kind: {k: {"shape": list(v.shape), "data": v.ravel().tolist()} for k, v in moments[kind].items()}
                    for kind in ("m", "v")
                },
            }
        )
        node_script = """
import {executeCPU} from './ygaraty/backends/webgpu/browser/sdk_cpu.mjs';
import {supportsF32ResidentTraining} from './ygaraty/backends/webgpu/browser/resident_training_plan.mjs';
const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const toT = (o) => ({shape: o.shape, data: Float64Array.from(o.data)});
const weights = Object.fromEntries(Object.entries(payload.weights).map(([k, v]) => [k, toT(v)]));
const moments = {
  m: Object.fromEntries(Object.entries(payload.moments.m).map(([k, v]) => [k, toT(v)])),
  v: Object.fromEntries(Object.entries(payload.moments.v).map(([k, v]) => [k, toT(v)])),
};
const constants = Object.fromEntries(Object.entries(payload.plan.constants).map(([k, v]) => [k, toT(v)]));
const admitted = supportsF32ResidentTraining({weights, moments, steps: [{plan: payload.plan, constants}]});
const env = new Map(Object.entries(constants));
for (const [k, pid] of Object.entries(payload.plan.parameters)) env.set(pid, weights[k]);
for (const kind of ['m', 'v']) {
  for (const [k, sid] of Object.entries(payload.plan.state_parameters[kind])) env.set(sid, moments[kind][k]);
}
for (const task of payload.plan.tasks) {
  const ins = task.inputs.map((r) => env.get(r.value));
  env.set(task.id, executeCPU(task.op, ins, task.attrs || {}, task.shape));
}
const loss = env.get(payload.plan.loss).data[0];
console.log(JSON.stringify({admitted, loss}));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            input=plan_json,
            text=True,
            capture_output=True,
            cwd=REPO_ROOT,
            check=True,
        )
        js_out = json.loads(proc.stdout.strip())
        self.assertTrue(js_out["admitted"])
        self.assertAlmostEqual(js_out["loss"], py_loss, places=4)

    def test_native_gpu_long_context_4096_causal_and_cross_gqa(self):
        # Static check: no 2048-entry shared memory cap remains in any generated shader.
        native_dir = REPO_ROOT / "ygaraty" / "backends" / "native" / "training"
        for fname in ("metal_training.metal", "vulkan_training.comp", "hip_training.hip"):
            src = (native_dir / fname).read_text(encoding="utf-8")
            self.assertNotIn("s_lse[2048]", src)
            self.assertNotIn("s_d[2048]", src)

        if not is_native_training_available():
            self.skipTest("Native GPU runtime not available")
        try:
            ex = NativeTrainingExecutor(mixed_precision=False)
        except Exception as exc:
            self.skipTest(f"Native GPU context unavailable: {exc}")

        from ygaraty.backends.native.training.executor import CpuStepScheduleExecutor

        cpu_ex = CpuStepScheduleExecutor()
        rng = np.random.default_rng(314)
        try:
            # 1. Causal GQA at T=4096 (> 2048!) with exact GPU vs CPU forward+backward parity
            T_long = 4096
            spec_4k = ModelSpec(
                name="gqa-causal-4096",
                inputs={
                    "tokens": Input((1, T_long), dtype="int32"),
                    "targets": Input((1, T_long), dtype="int32"),
                },
                layers=[
                    Embedding(vocab=32, dim=64, input="tokens", name="tok_emb"),
                    Residual([RMSNorm(name="n1"), CausalMHA(heads=4, kv_heads=2, name="attn")]),
                    RMSNorm(name="nf"),
                    Linear(32, bias=False, name="lm_head"),
                ],
                loss=CrossEntropy(targets="targets"),
            )
            compiled_4k = spec_4k.compile(backward=True)
            plan_4k, w_4k, m_4k = lower_shape_tape_to_step_plan(compiled_4k, seed=2026)
            batch_4k = {
                "tokens": rng.integers(1, 32, size=T_long, dtype=np.int64),
                "targets": rng.integers(1, 32, size=T_long, dtype=np.int64),
            }
            gpu_sched = ex.compile_step_schedule(plan_4k, w_4k, m_4k)
            cpu_sched = cpu_ex.compile_step_schedule(plan_4k, w_4k, m_4k)
            ex.set_compiled_batch(gpu_sched, batch_4k)
            cpu_ex.set_compiled_batch(cpu_sched, batch_4k)
            gl, _ = ex.step_compiled(gpu_sched, 1)
            cl, _ = cpu_ex.step_compiled(cpu_sched, 1)
            np.testing.assert_allclose(gl, cl, rtol=1e-4, atol=1e-4)
            gw = ex.read_compiled_weights(gpu_sched)
            cw = cpu_ex.read_compiled_weights(cpu_sched)
            for k in cw:
                np.testing.assert_allclose(gw[k], cw[k], rtol=5e-4, atol=5e-4)

            # Verify dynamic bucket switch on the same T=4096 compiled schedule (B=2, T=2048)
            ex.set_compiled_bucket(gpu_sched, seq_len=2048)
            gl2, _ = ex.step_compiled(gpu_sched, 2)
            self.assertTrue(np.isfinite(gl2))

            # 2. Cross-attention GQA at Tq=2304 (> 2048!), Tkv=128 with GPU vs CPU parity
            spec_cx = ModelSpec(
                name="gqa-cross-2304",
                inputs={
                    "src_tokens": Input((1, 128), dtype="int32"),
                    "tgt_tokens": Input((1, 2304), dtype="int32"),
                    "targets": Input((1, 2304), dtype="int32"),
                },
                layers=[
                    Embedding(vocab=32, dim=64, input="src_tokens", name="tok_emb", wire_out="enc"),
                    Embedding(vocab=32, dim=64, input="tgt_tokens", tie="tok_emb"),
                    Residual([RMSNorm(name="dn1"), CrossMHA(heads=4, kv_heads=2, kv="enc", name="xattn")]),
                    RMSNorm(name="dnf"),
                    Linear(32, bias=False, name="lm_head"),
                ],
                loss=CrossEntropy(targets="targets"),
            )
            compiled_cx = spec_cx.compile(backward=True)
            plan_cx, w_cx, m_cx = lower_shape_tape_to_step_plan(compiled_cx, seed=2026)
            batch_cx = {
                "src_tokens": rng.integers(1, 32, size=128, dtype=np.int64),
                "tgt_tokens": rng.integers(1, 32, size=2304, dtype=np.int64),
                "targets": rng.integers(1, 32, size=2304, dtype=np.int64),
            }
            gpu_cx = ex.compile_step_schedule(plan_cx, w_cx, m_cx)
            cpu_cx = cpu_ex.compile_step_schedule(plan_cx, w_cx, m_cx)
            ex.set_compiled_batch(gpu_cx, batch_cx)
            cpu_ex.set_compiled_batch(cpu_cx, batch_cx)
            gl_cx, _ = ex.step_compiled(gpu_cx, 1)
            cl_cx, _ = cpu_ex.step_compiled(cpu_cx, 1)
            np.testing.assert_allclose(gl_cx, cl_cx, rtol=1e-4, atol=1e-4)
            gw_cx = ex.read_compiled_weights(gpu_cx)
            cw_cx = cpu_ex.read_compiled_weights(cpu_cx)
            for k in cw_cx:
                np.testing.assert_allclose(gw_cx[k], cw_cx[k], rtol=5e-4, atol=5e-4)
        finally:
            ex.close()

    def test_native_gpu_fp16_activation_arena_saves_vram_and_preserves_parity(self):
        if not is_native_training_available():
            self.skipTest("Native GPU runtime not available")
        try:
            ex_f32 = NativeTrainingExecutor(mixed_precision=True, fp16_activations=False)
            ex_f16 = NativeTrainingExecutor(mixed_precision=True, fp16_activations=True)
        except Exception as exc:
            self.skipTest(f"Native GPU context unavailable: {exc}")
        try:
            if not ex_f16.fp16_activations:
                self.skipTest("GPU does not report supports_fp16")
            spec = ModelSpec(
                name="fp16-arena-gqa-4L",
                inputs={
                    "tokens": Input((2, 256), dtype="int32"),
                    "targets": Input((2, 256), dtype="int32"),
                },
                layers=[
                    Embedding(vocab=256, dim=256, input="tokens", name="tok_emb"),
                    Residual([RMSNorm(name="l0_n1"), CausalMHA(heads=4, kv_heads=2, name="l0_attn")]),
                    Residual([RMSNorm(name="l1_n1"), CausalMHA(heads=4, kv_heads=2, name="l1_attn")]),
                    Residual([RMSNorm(name="l2_n1"), CausalMHA(heads=4, kv_heads=2, name="l2_attn")]),
                    Residual([RMSNorm(name="l3_n1"), CausalMHA(heads=4, kv_heads=2, name="l3_attn")]),
                    RMSNorm(name="nf"),
                    Linear(256, bias=False, tie="tok_emb", name="lm_head"),
                ],
                loss=CrossEntropy(targets="targets"),
            )
            plan, w, m = lower_shape_tape_to_step_plan(spec.compile(backward=True), seed=2026)
            rng = np.random.default_rng(99)
            batch = {
                "tokens": rng.integers(1, 256, size=512, dtype=np.int64),
                "targets": rng.integers(1, 256, size=512, dtype=np.int64),
            }
            sc32 = ex_f32.compile_step_schedule(plan, w, m)
            sc16 = ex_f16.compile_step_schedule(plan, w, m)
            # Packed FP16 forward activation arena must be meaningfully smaller than FP32 arena!
            self.assertLess(sc16["arena_bytes"], sc32["arena_bytes"] * 0.80)

            ex_f32.set_compiled_batch(sc32, batch)
            ex_f16.set_compiled_batch(sc16, batch)
            losses32, losses16 = [], []
            for step_idx in (1, 2, 3):
                l32, _ = ex_f32.step_compiled(sc32, step_idx)
                l16, _ = ex_f16.step_compiled(sc16, step_idx)
                losses32.append(l32)
                losses16.append(l16)
            np.testing.assert_allclose(losses16, losses32, rtol=5e-3, atol=5e-3)
            self.assertLess(losses16[-1], losses16[0])
        finally:
            ex_f32.close()
            ex_f16.close()


if __name__ == "__main__":
    unittest.main()
