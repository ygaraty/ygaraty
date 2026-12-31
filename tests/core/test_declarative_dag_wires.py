"""Tests for Phase 3: named wires (in/as), Parallel gating, skip connections, cross-attn, multi-loss."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from ygaraty.backends.native.training.kernel_codegen import CONV_OPS, POINT_OPS
from ygaraty.runtime.local import execute_plan
from ygaraty.spec import (
    Activation,
    AdamW,
    Add,
    ConcatColumns,
    CrossEntropy,
    CrossMHA,
    Embedding,
    Input,
    LayerNorm,
    Linear,
    MSE,
    ModelSpec,
    Mul,
    Parallel,
    SGD,
)
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


class DeclarativeDAGWiresTests(unittest.TestCase):
    def test_gated_mlp_with_parallel_mul_and_named_wires(self):
        # Gated FFN via Parallel(merge="mul")
        model = ModelSpec(
            name="gated-ffn",
            inputs={"x": Input((4, 8)), "targets": Input((4, 4))},
            layers=[
                LayerNorm(name="ln", wire_out="normed"),
                Parallel(
                    [
                        [Linear(16, bias=False, name="w_gate"), Activation("sigmoid")],
                        [Linear(16, bias=False, name="w_up")],
                    ],
                    merge="mul",
                    wire_in="normed",
                    wire_out="gated",
                ),
                Linear(4, bias=True, name="w_down", wire_in="gated"),
            ],
            loss=MSE(targets="targets"),
            optimizer=AdamW(lr=1e-2),
        )
        # Lossless JSON dict round-trip
        self.assertEqual(model, ModelSpec.from_dict(model.to_dict()))

        plan, weights, moments = model.to_step_plan(seed=17)
        rng = np.random.default_rng(3)
        plan.constants["x"] = rng.normal(size=(4, 8)).astype(np.float32)
        plan.constants["targets"] = rng.normal(size=(4, 4)).astype(np.float32)

        env = dict(plan.constants)
        for name, pid in plan.parameters.items():
            env[pid] = weights[name].astype(np.float64)
        for kind in ("m", "v"):
            for name, sid in plan.state_parameters[kind].items():
                env[sid] = moments[kind][name].astype(np.float64)

        out = execute_plan(plan.tasks, env, [plan.loss, *plan.updates.values()])
        self.assertTrue(np.isfinite(float(out[plan.loss].item())))
        for name, pid in plan.parameters.items():
            self.assertEqual(out[plan.updates[pid]].shape, weights[name].shape)

    def test_explicit_skip_connections_concat_and_add_and_mul(self):
        model = ModelSpec(
            name="skip-dag",
            inputs={"x": Input((3, 6)), "targets": Input((3, 4))},
            layers=[
                Linear(8, bias=False, name="enc", wire_out="skip0"),
                Activation("relu"),
                Linear(8, bias=False, name="mid", wire_out="deep"),
                Add(["skip0", "deep"], wire_out="summed"),
                Mul(["skip0", "deep"], wire_out="gated"),
                ConcatColumns(["summed", "gated"], wire_out="joined"),
                Linear(4, bias=True, name="out_proj", wire_in="joined"),
            ],
            loss=MSE(targets="targets"),
            optimizer=SGD(lr=0.05),
        )
        self.assertEqual(model, ModelSpec.from_dict(model.to_dict()))
        compiled = model.compile(backward=True)
        self.assertIn("skip0", compiled.wires)
        self.assertIn("joined", compiled.wires)
        self.assertEqual(compiled.tape.shapes[compiled.wires["joined"]], (3, 16))
        self.assertEqual(compiled.tape.shapes[compiled.output], (3, 4))
        for p in compiled.parameters:
            self.assertIn(p, compiled.tape.gradients)

    def test_multi_loss_dag_with_named_prediction_wires(self):
        model = ModelSpec(
            name="multi-task-dag",
            inputs={
                "x": Input((4, 8)),
                "cls_targets": Input((4,), dtype="int32"),
                "reg_targets": Input((4, 2)),
            },
            layers=[
                Linear(12, name="trunk", wire_out="h"),
                Activation("relu", wire_in="h", wire_out="h_act"),
                Linear(5, name="cls_head", wire_in="h_act", wire_out="cls_logits"),
                Linear(2, name="reg_head", wire_in="h_act", wire_out="reg_pred"),
            ],
            loss=[
                CrossEntropy(targets="cls_targets", input="cls_logits", weight=1.0),
                MSE(targets="reg_targets", input="reg_pred", weight=0.25),
            ],
            optimizer=SGD(lr=0.01),
        )
        self.assertEqual(model, ModelSpec.from_dict(model.to_dict()))
        plan, weights, moments = model.to_step_plan(seed=5)
        rng = np.random.default_rng(9)
        plan.constants["x"] = rng.normal(size=(4, 8)).astype(np.float32)
        plan.constants["reg_targets"] = rng.normal(size=(4, 2)).astype(np.float32)

        env = dict(plan.constants)
        for name, pid in plan.parameters.items():
            env[pid] = weights[name].astype(np.float64)
        out = execute_plan(plan.tasks, env, [plan.loss, *plan.updates.values()])
        self.assertGreater(float(out[plan.loss].item()), 0.0)
        # Both heads must receive non-zero gradient updates
        self.assertFalse(
            np.allclose(out[plan.updates["cls_head_w"]], weights["cls_head_w"])
        )
        self.assertFalse(
            np.allclose(out[plan.updates["reg_head_w"]], weights["reg_head_w"])
        )

    def test_encoder_decoder_translation_recipe_is_declarative_dag(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")

        path = RECIPES_DIR / "transformer_translation.json"
        spec = ModelSpec.load(path)
        self.assertEqual(spec, ModelSpec.from_dict(spec.to_dict()))

        loaded = load_recipe_file(path)
        self.assertTrue(loaded.is_declarative())
        compiled = loaded.to_shape_tape(backward=True)
        self.assertIn("enc_out", compiled.wires)
        self.assertEqual(compiled.summary["enc_layers"], 1)
        self.assertEqual(compiled.summary["layers"], 1)
        self.assertEqual(compiled.summary["src_seq_len"], 8)
        self.assertEqual(compiled.summary["seq_len"], 8)
        for p in compiled.parameters:
            self.assertIn(p, compiled.tape.gradients)

        plan, weights, _ = loaded.to_step_plan(seed=2026)
        valid_ops = set(POINT_OPS) | set(CONV_OPS) | {"matmul", "add_many", "assemble"}
        for t in plan.tasks:
            self.assertIn(t.op, valid_ops, f"Unsupported native op: {t.op}")
        self.assertIn("d0_cross_attn_wq", weights)
        self.assertIn("d0_cross_attn_wkv", weights)

        # Backward compatibility with local TransformerRecipe
        local = loaded.to_local_recipe()
        self.assertEqual(local.config["vocab"], 16)
        self.assertEqual(local.config["layers"], 1)

    def test_undefined_wire_raises_clear_value_error(self):
        bad = ModelSpec(
            name="bad-wire",
            inputs={"x": Input((2, 4))},
            layers=[Linear(4, wire_in="does_not_exist")],
        )
        with self.assertRaisesRegex(ValueError, "does_not_exist"):
            bad.compile()

        bad_cross = ModelSpec(
            name="bad-cross",
            inputs={"src": Input((2, 4), dtype="int32")},
            layers=[
                Embedding(16, 8, input="src", wire_out="e"),
                CrossMHA(heads=2, kv="missing_enc"),
            ],
        )
        with self.assertRaisesRegex(ValueError, "missing_enc"):
            bad_cross.compile()
