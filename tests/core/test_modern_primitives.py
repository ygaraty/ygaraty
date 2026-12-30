"""Tests for Phase 5: differentiable rms_norm, silu, rope (finite-diff, CPU/GPU parity, llama_tiny.json)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from ygaraty import ModelSpec, Tape
from ygaraty.backends.native.training.executor import (
    NativeTrainingExecutor,
    is_native_training_available,
)
from ygaraty.backends.native.training.kernel_codegen import CONV_OPS, POINT_OPS
from ygaraty.runtime import evaluate
from ygaraty.runtime.local import execute_plan
from ygaraty.spec import (
    Activation,
    AdamW,
    Input,
    Linear,
    MSE,
    Parallel,
    RMSNorm,
    RoPE,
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


def _finite_diff_check(build_loss, params_dict, eps=1e-6):
    tape, loss_id = build_loss(params_dict)
    tape.backward(loss_id)
    vals = evaluate(tape)
    for name, arr in params_dict.items():
        analytic = vals[tape.gradients[name]]
        numeric = np.zeros_like(arr)
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            p_plus = {k: v.copy() for k, v in params_dict.items()}
            p_minus = {k: v.copy() for k, v in params_dict.items()}
            p_plus[name][idx] += eps
            p_minus[name][idx] -= eps
            t_p, l_p = build_loss(p_plus)
            t_m, l_m = build_loss(p_minus)
            numeric[idx] = (
                float(evaluate(t_p)[l_p].item()) - float(evaluate(t_m)[l_m].item())
            ) / (2.0 * eps)
            it.iternext()
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


class ModernPrimitivesTests(unittest.TestCase):
    def test_silu_finite_difference_gradient(self):
        rng = np.random.default_rng(1)
        x0 = rng.normal(size=(3, 5))
        u = rng.normal(size=(3, 5))

        def build(p):
            t = Tape()
            x = t.parameter("x", p["x"])
            wt = t.input("u", u)
            y = t.silu(x)
            return t, t.sum(t.mul(y, wt))

        _finite_diff_check(build, {"x": x0})

    def test_rms_norm_finite_difference_gradients(self):
        rng = np.random.default_rng(2)
        x0 = rng.normal(size=(3, 6))
        w0 = rng.normal(1.0, 0.2, size=(1, 6))
        u = rng.normal(size=(3, 6))

        def build(p):
            t = Tape()
            x = t.parameter("x", p["x"])
            w = t.parameter("w", p["w"])
            wt = t.input("u", u)
            y = t.rms_norm(x, w, epsilon=1e-5)
            return t, t.sum(t.mul(y, wt))

        _finite_diff_check(build, {"x": x0, "w": w0})

    def test_rope_finite_difference_gradient(self):
        rng = np.random.default_rng(3)
        x0 = rng.normal(size=(8, 12))  # B=2, T=4, D=12 (2 heads x head_dim=6)
        u = rng.normal(size=(8, 12))

        def build(p):
            t = Tape()
            x = t.parameter("x", p["x"])
            wt = t.input("u", u)
            y = t.rope(x, seq_len=4, head_dim=6, theta=10000.0)
            return t, t.sum(t.mul(y, wt))

        _finite_diff_check(build, {"x": x0})

    def test_rmsnorm_rope_swiglu_cpu_and_native_gpu_parity(self):
        spec = ModelSpec(
            name="rmsnorm-rope-swiglu",
            inputs={"x": Input((4, 8)), "targets": Input((4, 4))},
            layers=[
                RMSNorm(name="norm"),
                RoPE(heads=2, seq_len=2, theta=10000.0),
                Parallel(
                    [
                        [Linear(12, bias=False, name="w_gate"), Activation("silu")],
                        [Linear(12, bias=False, name="w_up")],
                    ],
                    merge="mul",
                ),
                Linear(4, bias=False, name="w_down"),
            ],
            loss=MSE(targets="targets"),
            optimizer=AdamW(lr=1e-2),
        )
        self.assertEqual(spec, ModelSpec.from_dict(spec.to_dict()))
        plan, weights, moments = spec.to_step_plan(seed=31)
        rng = np.random.default_rng(41)
        plan.constants["x"] = rng.normal(size=(4, 8)).astype(np.float32)
        plan.constants["targets"] = rng.normal(size=(4, 4)).astype(np.float32)

        env = dict(plan.constants)
        for name, pid in plan.parameters.items():
            env[pid] = weights[name].astype(np.float64)
        for kind in ("m", "v"):
            for name, sid in plan.state_parameters[kind].items():
                env[sid] = moments[kind][name].astype(np.float64)
        out = execute_plan(plan.tasks, env, [plan.loss, *plan.updates.values()])
        cpu_loss = float(out[plan.loss].item())
        cpu_w = {n: out[plan.updates[pid]].astype(np.float32) for n, pid in plan.parameters.items()}
        self.assertTrue(np.isfinite(cpu_loss) and cpu_loss > 0.0)

        ex = _try_native_executor(mixed_precision=False)
        if ex is not None:
            try:
                gpu_w, _, losses, _ = ex.run_round([plan], weights, moments)
                np.testing.assert_allclose(losses[0], cpu_loss, rtol=1e-4, atol=1e-4)
                for k in weights:
                    np.testing.assert_allclose(gpu_w[k], cpu_w[k], rtol=1e-4, atol=1e-4)
            finally:
                ex.close()

    def test_bundled_llama_tiny_recipe_compiles_and_trains_natively(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")

        path = RECIPES_DIR / "llama_tiny.json"
        spec = ModelSpec.load(path)
        self.assertEqual(spec, ModelSpec.from_dict(spec.to_dict()))

        loaded = load_recipe_file(path)
        self.assertTrue(loaded.is_declarative())
        plan, weights, moments = loaded.to_step_plan(seed=2026)

        valid_ops = set(POINT_OPS) | set(CONV_OPS) | {"matmul", "add_many", "assemble"}
        for t in plan.tasks:
            self.assertIn(t.op, valid_ops, f"Unsupported native op: {t.op}")

        ex = _try_native_executor(mixed_precision=False)
        if ex is not None:
            try:
                compiled = ex.compile_step_schedule(plan, weights, moments)
                rng = np.random.default_rng(7)
                inp = rng.integers(0, 512, size=64, dtype=np.uint32)
                tgt = rng.integers(0, 512, size=64, dtype=np.uint32)
                ex.set_compiled_tokens(compiled, inp, tgt)
                loss1, _ = ex.step_compiled(compiled, 1)
                loss2, _ = ex.step_compiled(compiled, 2)
                self.assertTrue(np.isfinite(loss1) and np.isfinite(loss2))
                self.assertLess(loss2, loss1)
            finally:
                ex.close()
