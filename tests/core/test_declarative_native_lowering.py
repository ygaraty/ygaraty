"""Tests for Phase 2: generic ShapeTape -> native GPU StepPlan lowering and CPU/GPU parity."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from ygaraty.backends.native.training.executor import (
    NativeTrainingExecutor,
    is_native_training_available,
)
from ygaraty.backends.native.training.kernel_codegen import CONV_OPS, POINT_OPS
from ygaraty.runtime.local import execute_plan
from ygaraty.spec import (
    Activation,
    AdamW,
    AvgPool2d,
    CausalMHA,
    Conv2d,
    CrossEntropy,
    Embedding,
    Input,
    LayerNorm,
    Linear,
    MSE,
    MaxPool2d,
    ModelSpec,
    Muon,
    Repeat,
    Residual,
    SGD,
)
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


def _try_native_executor(*, mixed_precision: bool = False):
    import subprocess

    if not is_native_training_available():
        return None
    try:
        return NativeTrainingExecutor(mixed_precision=mixed_precision)
    except (RuntimeError, OSError, subprocess.CalledProcessError):
        return None


def _run_step_plan_cpu(plan, weights, moments):
    """Execute a whole-tensor StepPlan on the reference CPU runtime."""
    env = dict(plan.constants)
    for name, pid in plan.parameters.items():
        env[pid] = weights[name].astype(np.float64)
    for kind in ("m", "v"):
        for name, sid in plan.state_parameters[kind].items():
            env[sid] = moments[kind][name].astype(np.float64)
    targets = [plan.loss, *plan.updates.values()]
    out = execute_plan(plan.tasks, env, targets)
    loss = float(out[plan.loss].item())
    next_w = {
        name: out[plan.updates[pid]].astype(np.float32)
        for name, pid in plan.parameters.items()
    }
    next_m = {
        kind: {
            name: out[plan.updates[sid]].astype(np.float32)
            for name, sid in plan.state_parameters[kind].items()
        }
        for kind in ("m", "v")
    }
    return loss, next_w, next_m


class DeclarativeNativeLoweringTests(unittest.TestCase):
    def test_mlp_mse_adamw_step_plan_cpu_and_native_parity(self):
        spec = ModelSpec(
            name="mlp-mse-adam",
            inputs={"x": Input((4, 6)), "targets": Input((4, 2))},
            layers=[
                Linear(8, bias=True, name="fc1"),
                Activation("relu"),
                Linear(2, bias=True, name="fc2"),
            ],
            loss=MSE(targets="targets"),
            optimizer=AdamW(lr=1e-2, weight_decay=0.0, clip_norm=1.0),
        )
        plan, weights, moments = spec.to_step_plan(seed=42)
        rng = np.random.default_rng(7)
        plan.constants["x"] = rng.normal(size=(4, 6)).astype(np.float32)
        plan.constants["targets"] = rng.normal(size=(4, 2)).astype(np.float32)

        # Every task op must be natively supported
        valid_ops = set(POINT_OPS) | set(CONV_OPS) | {"matmul", "add_many", "assemble"}
        for t in plan.tasks:
            self.assertIn(t.op, valid_ops, f"Unsupported native op: {t.op}")

        cpu_loss, cpu_w, _ = _run_step_plan_cpu(plan, weights, moments)
        self.assertTrue(np.isfinite(cpu_loss))
        self.assertGreater(cpu_loss, 0.0)

        ex = _try_native_executor(mixed_precision=False)
        if ex is not None:
            try:
                gpu_w, gpu_m, losses, _stats = ex.run_round([plan], weights, moments)
                self.assertEqual(len(losses), 1)
                np.testing.assert_allclose(losses[0], cpu_loss, rtol=1e-4, atol=1e-4)
                for k in weights:
                    np.testing.assert_allclose(gpu_w[k], cpu_w[k], rtol=1e-4, atol=1e-4)
            finally:
                ex.close()

    def test_convnet_cross_entropy_sgd_cpu_and_native_parity(self):
        spec = ModelSpec(
            name="conv-sgd",
            inputs={
                "images": Input((2, 1, 8, 8)),
                "targets": Input((2,), dtype="int32"),
            },
            layers=[
                Conv2d(4, name="c0"),
                Activation("relu"),
                MaxPool2d(),
                Conv2d(4, name="c1"),
                Activation("relu"),
                AvgPool2d(),
                Linear(5, bias=True, name="head"),
            ],
            loss=CrossEntropy(targets="targets"),
            optimizer=SGD(lr=0.05),
        )
        plan, weights, moments = spec.to_step_plan(seed=11)
        self.assertEqual(plan.state_parameters, {"m": {}, "v": {}})
        rng = np.random.default_rng(19)
        plan.constants["images"] = rng.normal(size=(2, 64)).astype(np.float32)

        cpu_loss, cpu_w, _ = _run_step_plan_cpu(plan, weights, moments)
        self.assertTrue(np.isfinite(cpu_loss))

        ex = _try_native_executor(mixed_precision=False)
        if ex is not None:
            try:
                gpu_w, _, losses, _stats = ex.run_round([plan], weights, moments)
                np.testing.assert_allclose(losses[0], cpu_loss, rtol=1e-4, atol=1e-4)
                for k in weights:
                    np.testing.assert_allclose(gpu_w[k], cpu_w[k], rtol=1e-4, atol=1e-4)
            finally:
                ex.close()

    def test_causal_lm_declarative_step_plan_compiles_and_steps_natively(self):
        spec = ModelSpec(
            name="tiny-causal-native",
            inputs={
                "tokens": Input((2, 16), dtype="int32"),
                "targets": Input((2, 16), dtype="int32"),
            },
            layers=[
                Embedding(vocab=64, dim=32, input="tokens", name="tok_emb"),
                Repeat(
                    2,
                    prefix="l",
                    layers=[
                        Residual([LayerNorm(name="ln1"), CausalMHA(heads=4, name="attn")]),
                        Residual(
                            [
                                LayerNorm(name="ln2"),
                                Linear(64, bias=False, name="ffn_up"),
                                Activation("relu"),
                                Linear(32, bias=False, name="ffn_down"),
                            ]
                        ),
                    ],
                ),
                LayerNorm(name="ln_f"),
                Linear(64, bias=False, name="lm_head"),
            ],
            loss=CrossEntropy(targets="targets"),
            optimizer=Muon(lr=1e-3, muon_lr_mult=5.0),
        )
        plan, weights, moments = spec.to_step_plan(seed=101)
        valid_ops = set(POINT_OPS) | set(CONV_OPS) | {"matmul", "add_many", "assemble"}
        for t in plan.tasks:
            self.assertIn(t.op, valid_ops, f"Unsupported native op: {t.op}")

        ex = _try_native_executor(mixed_precision=False)
        if ex is not None:
            try:
                compiled = ex.compile_step_schedule(plan, weights, moments)
                rng = np.random.default_rng(5)
                inp = rng.integers(0, 64, size=32, dtype=np.uint32)
                tgt = rng.integers(0, 64, size=32, dtype=np.uint32)
                ex.set_compiled_tokens(compiled, inp, tgt)
                loss1, _ = ex.step_compiled(compiled, 1)
                loss2, _ = ex.step_compiled(compiled, 2)
                self.assertTrue(np.isfinite(loss1) and np.isfinite(loss2))
                self.assertLess(loss2, loss1)
            finally:
                ex.close()

    def test_modifying_model_spec_changes_lowered_step_plan(self):
        base = ModelSpec(
            name="base",
            inputs={"x": Input((2, 8)), "targets": Input((2, 4))},
            layers=[Linear(4, name="fc0")],
            loss=MSE(),
            optimizer=AdamW(lr=1e-3),
        )
        deeper = ModelSpec(
            name="deeper",
            inputs={"x": Input((2, 8)), "targets": Input((2, 4))},
            layers=[Linear(16, name="fc0"), Activation("relu"), Linear(4, name="fc1")],
            loss=MSE(),
            optimizer=AdamW(lr=1e-3),
        )
        p_base, w_base, _ = base.to_step_plan()
        p_deep, w_deep, _ = deeper.to_step_plan()
        self.assertGreater(len(p_deep.tasks), len(p_base.tasks))
        self.assertGreater(len(w_deep), len(w_base))
        self.assertIn("fc1_w", w_deep)
        self.assertNotIn("fc1_w", w_base)

    def test_inference_only_recipe_rejects_step_plan_lowering(self):
        inf = ModelSpec(
            name="inf",
            inputs={"x": Input((2, 4))},
            layers=[Linear(4)],
        )
        with self.assertRaises(ValueError):
            inf.to_step_plan()

    def test_bundled_causal_lm_tiny_json_lowers_to_step_plan(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")
        plan, weights, moments = load_recipe_file(
            RECIPES_DIR / "causal_lm_tiny.json"
        ).to_step_plan(seed=2026)
        self.assertIn("tok_emb", weights)
        self.assertIn("lm_head", weights)
        self.assertEqual(set(moments["m"]), set(weights))
        self.assertEqual(set(moments["v"]), set(weights))
