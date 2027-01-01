"""End-to-end tests for recipe-agnostic synchronous full-replica DiLoCo."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from ygaraty.backends.native.training.executor import (
    CpuStepScheduleExecutor,
    NativeTrainingExecutor,
    is_native_training_available,
)
from ygaraty.spec import (
    Activation,
    AdamW,
    CrossEntropy,
    Input,
    Linear,
    MSE,
    ModelSpec,
)
from ygaraty.training.__main__ import main as train_main
from ygaraty.training.lan_diloco_transformer import (
    load_recipe_training_data,
    run_coordinator,
    run_worker_node,
)
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


def _run_two_worker_diloco(
    bundle,
    *,
    rounds: int = 2,
    local_steps: tuple[int, int] = (2, 2),
    wire_dtype: str = "f32le",
    backend: str = "cpu",
    train_tokens: np.ndarray | None = None,
    val_tokens: np.ndarray | None = None,
    train_arrays: dict[str, np.ndarray] | None = None,
    val_arrays: dict[str, np.ndarray] | None = None,
    checkpoint_dir: Path | None = None,
    resume_from: Path | None = None,
    eval_interval: int = 1,
    seed: int = 2026,
) -> tuple[dict, list[dict]]:
    worker_reports: list[dict] = []
    worker_errors: list[Exception] = []
    worker_threads: list[threading.Thread] = []

    def on_listen(actual_port: int):
        for w_idx, h_steps in enumerate(local_steps):
            def _worker(h=h_steps, s=seed + w_idx):
                try:
                    rep = run_worker_node(
                        "127.0.0.1",
                        actual_port,
                        recipe_bundle=bundle,
                        local_steps=h,
                        seed=s,
                        mixed_precision=False,
                        wire_dtype=wire_dtype,
                        backend=backend,
                    )
                    worker_reports.append(rep)
                except Exception as exc:
                    worker_errors.append(exc)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            worker_threads.append(t)

    summary = run_coordinator(
        recipe_bundle=bundle,
        num_workers=len(local_steps),
        rounds=rounds,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        train_arrays=train_arrays,
        val_arrays=val_arrays,
        bind_host="127.0.0.1",
        port=0,
        seed=seed,
        wire_dtype=wire_dtype,
        backend=backend,
        checkpoint_dir=checkpoint_dir,
        resume_from=resume_from,
        eval_interval=eval_interval,
        on_listen=on_listen,
    )
    for t in worker_threads:
        t.join(30.0)
    if worker_errors:
        raise worker_errors[0]
    return summary, worker_reports


class GenericRecipeDiLoCoTests(unittest.TestCase):
    def test_is_declarative_true_for_python_model_spec_recipes(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")
        for rel in (
            "llama_tiny.py",
            "convnet_fashion_mnist.py",
            "transformer_translation.py",
            "custom_lm_spec.py",
            "llama_tiny.json",
            "convnet_fashion_mnist.json",
            "transformer_translation.json",
            "causal_lm_tiny.json",
        ):
            loaded = load_recipe_file(RECIPES_DIR / rel)
            self.assertTrue(loaded.is_declarative(), f"{rel} should be declarative")

    def test_two_worker_diloco_across_all_bundled_architectures(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")
        cases = [
            ("convnet_fashion_mnist.json", False),
            ("convnet_fashion_mnist.py", False),
            ("llama_tiny.json", True),
            ("llama_tiny.py", True),
            ("causal_lm_tiny.json", True),
            ("custom_lm_spec.py", True),
            ("transformer_translation.json", True),
            ("transformer_translation.py", True),
            ("custom_mlp_tape.py", False),
        ]
        for filename, expects_tokens in cases:
            with self.subTest(recipe=filename):
                loaded = load_recipe_file(RECIPES_DIR / filename)
                bundle = loaded.to_diloco_bundle()
                summary, reports = _run_two_worker_diloco(
                    bundle,
                    rounds=2,
                    local_steps=(2, 2),
                    wire_dtype="f32le",
                    backend="cpu",
                )
                self.assertEqual(summary["model"], bundle.name)
                self.assertEqual(summary["num_workers"], 2)
                self.assertEqual(summary["rounds"], 2)
                self.assertEqual(len(reports), 2)
                self.assertEqual(
                    summary["total_samples"], 2 * (2 + 2) * bundle.batch_size
                )
                self.assertTrue(np.isfinite(summary["val_loss_start"]))
                self.assertTrue(np.isfinite(summary["val_loss_end"]))
                if expects_tokens:
                    self.assertGreater(summary["total_tokens"], 0)
                else:
                    self.assertEqual(summary["total_tokens"], 0)

    def test_custom_mse_mlp_with_npz_data_sharding_learns_and_checkpoints(self):
        # Learnable linear+nonlinear regression task sharded over TCP via --data .npz
        rng = np.random.default_rng(123)
        n_train, n_val = 64, 16
        x_all = rng.normal(0.0, 1.0, size=(n_train + n_val, 6)).astype(np.float32)
        true_w = rng.normal(0.0, 0.8, size=(6, 2)).astype(np.float32)
        y_all = (np.maximum(x_all, 0.0) @ true_w + 0.1).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            recipe_path = tmp_path / "mse_mlp.json"
            recipe_path.write_text(
                json.dumps(
                    {
                        "name": "custom-mse-mlp",
                        "inputs": {
                            "x": {"dtype": "float32", "shape": [8, 6]},
                            "targets": {"dtype": "float32", "shape": [8, 2]},
                        },
                        "layers": [
                            {"op": "linear", "out": 16, "bias": True, "name": "fc1"},
                            {"op": "relu"},
                            {"op": "linear", "out": 2, "bias": True, "name": "fc2"},
                        ],
                        "loss": {"op": "mse", "targets": "targets"},
                        "optimizer": {"kind": "adamw", "lr": 0.03, "weight_decay": 0.0},
                    }
                ),
                encoding="utf-8",
            )
            npz_path = tmp_path / "dataset.npz"
            np.savez(
                npz_path,
                **{
                    "train/x": x_all[:n_train],
                    "train/targets": y_all[:n_train],
                    "val/x": x_all[n_train:],
                    "val/targets": y_all[n_train:],
                },
            )

            bundle = load_recipe_file(recipe_path).to_diloco_bundle()
            data = load_recipe_training_data(bundle, data_path=npz_path)
            self.assertEqual(data["source"], f"npz:{npz_path}")

            ckpt_dir = tmp_path / "ckpts"
            # Heterogeneous local_steps (2 vs 4) + checkpointing
            summary, reports = _run_two_worker_diloco(
                bundle,
                rounds=4,
                local_steps=(2, 4),
                train_arrays=data["train_arrays"],
                val_arrays=data["val_arrays"],
                checkpoint_dir=ckpt_dir,
                eval_interval=1,
            )
            self.assertEqual(summary["total_samples"], 4 * (2 + 4) * 8)
            self.assertLess(
                summary["val_loss_end"],
                summary["val_loss_start"],
                f"Expected MSE val loss to drop: {summary['val_loss_start']} -> {summary['val_loss_end']}",
            )
            self.assertTrue((ckpt_dir / "last.npz").is_file())
            self.assertTrue((ckpt_dir / "best.npz").is_file())

            # Resume from last.npz for 2 more rounds
            resumed, _ = _run_two_worker_diloco(
                bundle,
                rounds=2,
                local_steps=(2, 2),
                train_arrays=data["train_arrays"],
                val_arrays=data["val_arrays"],
                resume_from=ckpt_dir / "last.npz",
            )
            self.assertEqual(resumed["round_logs"][0]["round"], 5)
            self.assertLessEqual(resumed["val_loss_end"], summary["val_loss_start"])

    def test_multi_loss_dag_works_in_diloco(self):
        spec = ModelSpec(
            name="multi-loss-dag",
            inputs={
                "x": Input((4, 6)),
                "cls_targets": Input((4,), dtype="int32"),
                "reg_targets": Input((4, 2)),
            },
            layers=[
                Linear(12, bias=True, name="trunk"),
                Activation("relu", wire_out="h"),
                Linear(3, bias=True, wire_in="h", name="cls_head", wire_out="cls_logits"),
                Linear(2, bias=True, wire_in="h", name="reg_head", wire_out="reg_pred"),
            ],
            loss=[
                CrossEntropy(targets="cls_targets", input="cls_logits", weight=1.0),
                MSE(targets="reg_targets", input="reg_pred", weight=0.5),
            ],
            optimizer=AdamW(lr=0.01),
        )
        with tempfile.TemporaryDirectory() as tmp:
            recipe_path = Path(tmp) / "multi_loss.json"
            recipe_path.write_text(json.dumps(spec.to_dict()), encoding="utf-8")
            bundle = load_recipe_file(recipe_path).to_diloco_bundle()
            summary, reports = _run_two_worker_diloco(
                bundle, rounds=2, local_steps=(2, 2), backend="cpu"
            )
            self.assertEqual(len(reports), 2)
            self.assertTrue(np.isfinite(summary["val_loss_start"]))
            self.assertTrue(np.isfinite(summary["val_loss_end"]))

    def test_cli_train_distribution_diloco_with_convnet_and_llama(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("recipes/ directory not present")
        for rel in ("convnet_fashion_mnist.json", "llama_tiny.py"):
            with self.subTest(recipe=rel):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = train_main(
                        [
                            "--recipe",
                            str(RECIPES_DIR / rel),
                            "--distribution",
                            "diloco",
                            "--workers",
                            "1",
                            "--rounds",
                            "2",
                            "--local-steps",
                            "2",
                            "--port",
                            "0",
                            "--synthetic",
                            "--backend",
                            "cpu",
                        ]
                    )
                self.assertEqual(rc, 0)
                out = json.loads(buf.getvalue())
                self.assertEqual(out["rounds"], 2)
                self.assertEqual(out["num_workers"], 1)
                self.assertTrue(np.isfinite(out["val_loss_end"]))

    def test_compiled_schedule_gpu_cpu_parity_when_native_available(self):
        if not RECIPES_DIR.is_dir() or not is_native_training_available():
            self.skipTest("Native GPU runtime not available")
        try:
            ex_gpu = NativeTrainingExecutor(mixed_precision=False)
        except Exception as exc:
            self.skipTest(f"Native GPU context unavailable in this environment: {exc}")

        ex_cpu = CpuStepScheduleExecutor()
        try:
            for rel in (
                "convnet_fashion_mnist.json",
                "llama_tiny.json",
                "transformer_translation.json",
            ):
                bundle = load_recipe_file(RECIPES_DIR / rel).to_diloco_bundle()
                plan, w, m = bundle.step_plan_builder(2026)
                rng = np.random.default_rng(17)
                batch = {}
                for k, meta in bundle.input_schema.items():
                    sh = tuple(meta["shape"])
                    dt = meta["dtype"]
                    if dt.startswith("int") or dt.startswith("uint"):
                        hi = bundle.input_vocabs.get(k, bundle.target_classes.get(k, 2))
                        batch[k] = rng.integers(0, hi, size=sh, dtype=np.int32)
                    else:
                        batch[k] = rng.normal(0, 0.5, size=sh).astype(np.float32)

                c_cpu = ex_cpu.compile_step_schedule(plan, w, m)
                c_gpu = ex_gpu.compile_step_schedule(plan, w, m)
                ex_cpu.set_compiled_batch(c_cpu, batch)
                ex_gpu.set_compiled_batch(c_gpu, batch)
                l_cpu, _ = ex_cpu.step_compiled(c_cpu, 1)
                l_gpu, _ = ex_gpu.step_compiled(c_gpu, 1)
                np.testing.assert_allclose(l_gpu, l_cpu, rtol=1e-3, atol=1e-3)
                w_cpu = ex_cpu.read_compiled_weights(c_cpu)
                w_gpu = ex_gpu.read_compiled_weights(c_gpu)
                for name in w:
                    np.testing.assert_allclose(w_gpu[name], w_cpu[name], rtol=1e-3, atol=1e-3)
        finally:
            ex_gpu.close()

        # Also verify live 2-worker TCP DiLoCo directly on native GPU for non-LM (ConvNet) & Llama
        for rel in ("convnet_fashion_mnist.json", "llama_tiny.py"):
            bundle = load_recipe_file(RECIPES_DIR / rel).to_diloco_bundle()
            summary, reports = _run_two_worker_diloco(
                bundle, rounds=2, local_steps=(2, 2), wire_dtype="f32le", backend="auto"
            )
            self.assertEqual(len(reports), 2)
            self.assertNotEqual(reports[0]["backend"], "cpu")
            self.assertTrue(np.isfinite(summary["val_loss_end"]))


if __name__ == "__main__":
    unittest.main()
