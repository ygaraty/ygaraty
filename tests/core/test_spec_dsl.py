"""Tests for Phase 1: typed Python DSL (`ygaraty.spec`) and 1-to-1 JSON/TOML round-trip."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ygaraty import ModelSpec
from ygaraty.spec import (
    Activation,
    AdamW,
    AvgPool2d,
    CausalMHA,
    Conv2d,
    CrossEntropy,
    Dropout,
    Embedding,
    Input,
    LayerNorm,
    Linear,
    MSE,
    MaxPool2d,
    Muon,
    Repeat,
    Residual,
    SGD,
    Scale,
    Sum,
)
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


class ModelSpecDSLTests(unittest.TestCase):
    def test_bundled_json_recipes_roundtrip_identically_through_model_spec(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")

        for fname in (
            "causal_lm_tiny.json",
            "causal_lm_100m.json",
            "convnet_fashion_mnist.json",
        ):
            path = RECIPES_DIR / fname
            spec = ModelSpec.load(path)
            rebuilt = ModelSpec.from_dict(spec.to_dict())
            self.assertEqual(spec, rebuilt)

            compiled_a = load_recipe_file(path).to_shape_tape(backward=True)
            compiled_b = rebuilt.compile(backward=True)
            self.assertEqual(compiled_a.parameters, compiled_b.parameters)
            self.assertEqual(
                [compiled_a.tape.shapes[p] for p in compiled_a.parameters],
                [compiled_b.tape.shapes[p] for p in compiled_b.parameters],
            )
            self.assertEqual(len(compiled_a.tape.nodes), len(compiled_b.tape.nodes))

    def test_save_and_load_json_and_compile_backward(self):
        model = ModelSpec(
            name="tiny-spec-lm",
            inputs={
                "tokens": Input((2, 16), dtype="int32"),
                "targets": Input((2, 16), dtype="int32"),
            },
            layers=[
                Embedding(vocab=256, dim=32, input="tokens", name="tok_emb"),
                Repeat(
                    2,
                    prefix="l",
                    layers=[
                        Residual([LayerNorm(name="ln1"), CausalMHA(heads=4, dropout=0.1, name="attn")]),
                        Residual(
                            [
                                LayerNorm(name="ln2"),
                                Linear(64, bias=False, name="ffn_up"),
                                Activation("relu"),
                                Dropout(0.1),
                                Linear(32, bias=False, name="ffn_down"),
                            ]
                        ),
                    ],
                ),
                LayerNorm(name="ln_f"),
                Linear(256, bias=False, name="lm_head"),
            ],
            loss=CrossEntropy(targets="targets", label_smoothing=0.05),
            optimizer=AdamW(lr=5e-4, weight_decay=0.01, clip_norm=1.0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = model.save(Path(tmp) / "lm.json")
            loaded = ModelSpec.load(out)
            self.assertEqual(model, loaded)

            compiled = loaded.compile(backward=True)
            self.assertEqual(compiled.tape.shapes[compiled.output], (32, 256))
            self.assertEqual(compiled.tape.shapes[compiled.loss], (1, 1))
            for p in compiled.parameters:
                self.assertIn(p, compiled.tape.gradients)

            weights = loaded.init_weights(seed=99)
            self.assertEqual(set(weights), set(compiled.parameters))

    def test_python_recipe_file_with_model_spec_constant_and_factory(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "const_model.py"
            p1.write_text(
                "from ygaraty.spec import ModelSpec, Input, Embedding, Repeat, Residual, "
                "LayerNorm, CausalMHA, Linear, Activation, CrossEntropy, Muon\n"
                "MODEL = ModelSpec(\n"
                "    name='py-const-lm',\n"
                "    inputs={'tokens': Input((2, 32), dtype='int32'), 'targets': Input((2, 32), dtype='int32')},\n"
                "    layers=[\n"
                "        Embedding(512, 64, name='tok_emb'),\n"
                "        Repeat(3, layers=[\n"
                "            Residual([LayerNorm(name='ln1'), CausalMHA(heads=4, name='attn')]),\n"
                "            Residual([LayerNorm(name='ln2'), Linear(128, bias=False), Activation('relu'), Linear(64, bias=False)]),\n"
                "        ]),\n"
                "        LayerNorm(name='ln_f'),\n"
                "        Linear(512, bias=False, name='lm_head'),\n"
                "    ],\n"
                "    loss=CrossEntropy(),\n"
                "    optimizer=Muon(lr=1e-3, muon_lr_mult=15.0),\n"
                ")\n",
                encoding="utf-8",
            )
            loaded = load_recipe_file(p1)
            self.assertTrue(loaded.is_declarative())
            tier = loaded.to_transformer_tier_spec()
            self.assertEqual(tier.name, "py-const-lm")
            self.assertEqual(tier.layers, 3)
            self.assertEqual(tier.hidden, 64)
            self.assertEqual(tier.optimizer, "muon")
            self.assertAlmostEqual(tier.muon_lr_mult, 15.0)

        if RECIPES_DIR.is_dir():
            custom = load_recipe_file(RECIPES_DIR / "custom_lm_spec.py")
            compiled = custom.to_shape_tape(backward=True)
            self.assertEqual(compiled.summary["layers"], 2)
            self.assertEqual(compiled.summary["hidden"], 128)
            tier2 = custom.to_transformer_tier_spec()
            self.assertEqual(tier2.name, "custom-spec-lm")
            self.assertAlmostEqual(tier2.weight_decay, 0.01)

    def test_convnet_and_mse_and_inference_only_specs(self):
        conv = ModelSpec(
            name="mini-conv",
            dataset="fashion-mnist",
            inputs={"images": Input((4, 1, 16, 16)), "targets": Input((4,), dtype="int32")},
            layers=[
                Conv2d(4, name="c0"),
                Activation("relu"),
                MaxPool2d(),
                Conv2d(8, name="c1"),
                Activation("relu"),
                AvgPool2d(),
                Linear(10, bias=True, name="head"),
            ],
            loss=CrossEntropy(),
            optimizer=SGD(lr=0.05),
        )
        c_tape = conv.compile(backward=True)
        self.assertEqual(c_tape.tape.shapes[c_tape.output], (4, 10))
        self.assertEqual(c_tape.summary["channels"], [4, 8])

        reg = ModelSpec(
            name="mini-reg",
            inputs={"x": Input((3, 5)), "targets": Input((3, 2))},
            layers=[Linear(4), Activation("tanh"), Scale(0.5), Linear(2)],
            loss=MSE(targets="targets"),
        )
        r_tape = reg.compile(backward=True)
        self.assertEqual(r_tape.tape.shapes[r_tape.loss], (1, 1))

        inf = ModelSpec(
            name="inf-only",
            inputs={"x": Input((2, 8))},
            layers=[Linear(8), Activation("softmax")],
        )
        i_tape = inf.compile(backward=False)
        self.assertIsNone(i_tape.loss)
        self.assertEqual(i_tape.tape.shapes[i_tape.output], (2, 8))

        sum_spec = ModelSpec(
            name="sum-loss",
            inputs={"x": Input((2, 4))},
            layers=[Linear(2)],
            loss=Sum(),
        )
        self.assertEqual(sum_spec.compile(backward=True).tape.shapes["v2"], (1, 1))

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            Activation("invalid_act")
        with self.assertRaises(ValueError):
            Repeat(0, [Linear(4)])
        with self.assertRaises(ValueError):
            Residual([])
        with self.assertRaises(ValueError):
            Input((0, 4))
        with self.assertRaises(ValueError):
            ModelSpec(name="empty", inputs={"x": Input((2, 2))}, layers=[])

    def test_educational_python_recipes_match_json_counterparts_1_to_1(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")

        for stem in ("llama_tiny", "transformer_translation", "convnet_fashion_mnist"):
            json_spec = ModelSpec.load(RECIPES_DIR / f"{stem}.json")
            py_loaded = load_recipe_file(RECIPES_DIR / f"{stem}.py")
            py_spec = py_loaded.python_obj()
            self.assertEqual(py_spec, json_spec, f"Mismatch between {stem}.py and {stem}.json")

            t_json = json_spec.compile(backward=True)
            t_py = py_loaded.to_shape_tape(backward=True)
            self.assertEqual(t_json.parameters, t_py.parameters)
            self.assertEqual(len(t_json.tape.nodes), len(t_py.tape.nodes))

