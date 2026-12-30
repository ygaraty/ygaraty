"""Tests for file-based training recipes (`--recipe path/to/recipe.{json,toml,py}`)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ygaraty.training.launch import build_parser as build_serve_parser
from ygaraty.training.native_cli import main_plan
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


class FileBasedRecipeLoaderTests(unittest.TestCase):
    def test_load_bundled_json_recipes(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")
        tiny = load_recipe_file(RECIPES_DIR / "causal_lm_tiny.json")
        spec = tiny.to_transformer_tier_spec()
        self.assertEqual(spec.name, "tiny-causal-lm")
        self.assertEqual(spec.layers, 2)
        self.assertEqual(spec.hidden, 128)
        self.assertEqual(spec.heads, 4)

        pipe_recipe = load_recipe_file(RECIPES_DIR / "causal_lm_100m.json")
        ps = pipe_recipe.to_pipeline_spec()
        self.assertEqual(ps.name, "100m-causal-lm")
        self.assertEqual(ps.layers, 12)
        self.assertEqual(ps.hidden, 768)

        conv = load_recipe_file(RECIPES_DIR / "convnet_fashion_mnist.json")
        overrides = conv.serve_overrides()
        self.assertEqual(overrides["dataset"], "fashion-mnist")
        self.assertEqual(overrides["channels"], [8, 16, 16])
        self.assertEqual(overrides["optimizer"], "muon")

        trans = load_recipe_file(RECIPES_DIR / "transformer_translation.json")
        local_recipe = trans.to_local_recipe()
        self.assertEqual(local_recipe.config["vocab"], 16)
        self.assertEqual(local_recipe.config["layers"], 1)

    def test_load_python_recipe_and_explicit_symbol(self):
        with tempfile.TemporaryDirectory() as tmp:
            py_path = Path(tmp) / "my_mlp.py"
            py_path.write_text(
                "from ygaraty.training.mlp import MLPRecipe\n"
                "def build_recipe(*, learning_rate=None):\n"
                "    return MLPRecipe({'inputs': 4, 'hidden': [8], 'classes': 2}, learning_rate=learning_rate or 0.01)\n",
                encoding="utf-8",
            )
            loaded = load_recipe_file(py_path)
            recipe = loaded.to_local_recipe(learning_rate=0.05)
            self.assertEqual(recipe.learning_rate, 0.05)
            self.assertIn("layer0.weight", recipe.specs)

            loaded_sym = load_recipe_file(f"{py_path}:build_recipe")
            recipe2 = loaded_sym.to_local_recipe(learning_rate=0.02)
            self.assertEqual(recipe2.learning_rate, 0.02)

    def test_load_toml_recipe_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "custom.toml"
            p.write_text(
                'kind = "causal_lm"\n'
                'name = "toml-lm"\n'
                "layers = 4\n"
                "hidden = 256\n"
                "heads = 4\n"
                "vocab = 2048\n",
                encoding="utf-8",
            )
            spec = load_recipe_file(p).to_transformer_tier_spec()
            self.assertEqual(spec.name, "toml-lm")
            self.assertEqual(spec.layers, 4)
            self.assertEqual(spec.hidden, 256)
            self.assertEqual(spec.ffn, 1024)

    def test_train_plan_cli_accepts_recipe_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            recipe_path = Path(tmp) / "lm.json"
            recipe_path.write_text(
                json.dumps(
                    {
                        "kind": "causal_lm",
                        "name": "custom-100m",
                        "layers": 12,
                        "hidden": 768,
                        "ffn": 3072,
                        "heads": 12,
                        "vocab": 8192,
                        "micro_batch": 6,
                        "seq_len": 128,
                        "num_microbatches": 4,
                        "lr": 0.0003,
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main_plan(["--recipe", str(recipe_path)])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["model"], "custom-100m")
            self.assertEqual(sum(plan["stage_layer_splits"]), 12)

    def test_train_serve_parser_accepts_recipe_flag(self):
        parser = build_serve_parser()
        args = parser.parse_args(
            ["--recipe", "recipes/convnet_fashion_mnist.json", "--num-workers", "2"]
        )
        self.assertTrue(args.recipe.endswith("convnet_fashion_mnist.json"))

    def test_declarative_bundled_recipes_compile_to_shape_tape(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")

        from ygaraty.compiler.graph.declarative import init_weights_from_tape

        tiny = load_recipe_file(RECIPES_DIR / "causal_lm_tiny.json")
        self.assertTrue(tiny.is_declarative())
        compiled = tiny.to_shape_tape(backward=True)
        self.assertIsNotNone(compiled.loss)
        self.assertEqual(compiled.tape.shapes[compiled.output], (4 * 64, 1024))
        self.assertEqual(compiled.tape.shapes[compiled.loss], (1, 1))
        self.assertEqual(compiled.summary["layers"], 2)
        self.assertEqual(compiled.summary["hidden"], 128)
        self.assertEqual(compiled.summary["ffn"], 512)
        self.assertEqual(compiled.summary["heads"], 4)
        self.assertEqual(compiled.summary["vocab"], 1024)
        # Every declared parameter must have a gradient after backward=True
        for p in compiled.parameters:
            self.assertIn(p, compiled.tape.gradients)
        weights = init_weights_from_tape(compiled, seed=7)
        self.assertEqual(set(weights), set(compiled.parameters))

        conv = load_recipe_file(RECIPES_DIR / "convnet_fashion_mnist.json")
        self.assertTrue(conv.is_declarative())
        conv_tape = conv.to_shape_tape(backward=True)
        self.assertEqual(conv_tape.tape.shapes[conv_tape.output], (8, 10))
        self.assertEqual(conv_tape.summary["channels"], [8, 16, 16])
        for p in conv_tape.parameters:
            self.assertIn(p, conv_tape.tape.gradients)

    def test_declarative_custom_mlp_mse_executes_forward_and_backward_on_cpu(self):
        import numpy as np

        from ygaraty.compiler.graph.declarative import (
            build_shape_tape_from_spec,
            init_weights_from_tape,
        )
        from ygaraty.compiler.graph.plan import split
        from ygaraty.runtime.local import execute_plan

        spec = {
            "name": "custom-mlp-regressor",
            "inputs": {
                "x": {"dtype": "float32", "shape": [4, 6]},
                "targets": {"dtype": "float32", "shape": [4, 2]},
            },
            "layers": [
                {"op": "linear", "out": 8, "bias": True, "name": "fc1"},
                {"op": "relu"},
                {"op": "linear", "out": 2, "bias": True, "name": "fc2"},
            ],
            "loss": {"op": "mse", "targets": "targets"},
            "optimizer": {"kind": "sgd", "lr": 0.01},
        }
        compiled = build_shape_tape_from_spec(spec, backward=True)
        tasks = split(compiled.tape, tile_size=16)

        rng = np.random.default_rng(123)
        values = init_weights_from_tape(compiled, seed=123, dtype=np.float64)
        values["x"] = rng.normal(size=(4, 6))
        values["targets"] = rng.normal(size=(4, 2))
        # Seed scalar constant used by backward
        for name, meta in compiled.tape.values.items():
            if name not in values and meta.get("kind") == "constant":
                values[name] = np.asarray(meta["data"], dtype=np.float64)

        grads = [compiled.tape.gradients[p] for p in compiled.parameters]
        res = execute_plan(tasks, values, [compiled.loss, *grads])
        loss_val = float(res[compiled.loss].item())
        self.assertGreater(loss_val, 0.0)
        for p, g in zip(compiled.parameters, grads):
            self.assertEqual(res[g].shape, compiled.tape.shapes[p])

    def test_declarative_inference_only_recipe_without_loss(self):
        from ygaraty.compiler.graph.declarative import build_shape_tape_from_spec

        spec = {
            "name": "inference-only-block",
            "inputs": {"x": {"dtype": "float32", "shape": [2, 16]}},
            "layers": [
                {
                    "op": "residual",
                    "layers": [
                        {"op": "layer_norm", "name": "ln"},
                        {"op": "linear", "out": 16, "bias": False, "name": "proj"},
                    ],
                },
                {"op": "softmax"},
            ],
        }
        compiled = build_shape_tape_from_spec(spec, backward=False)
        self.assertIsNone(compiled.loss)
        self.assertEqual(compiled.tape.shapes[compiled.output], (2, 16))
        self.assertEqual(len(compiled.tape.gradients), 0)

    def test_weight_tying_on_embedding_and_transposed_lm_head(self):
        from ygaraty.spec import (
            CrossEntropy,
            Embedding,
            Input,
            Linear,
            ModelSpec,
            RMSNorm,
        )

        model = ModelSpec(
            name="tied-lm",
            inputs={
                "tokens": Input((2, 8), dtype="int32"),
                "targets": Input((2, 8), dtype="int32"),
            },
            layers=[
                Embedding(vocab=32, dim=16, input="tokens", name="tok_emb"),
                RMSNorm(name="norm_f"),
                Linear(out=32, bias=False, tie="tok_emb", name="lm_head"),
            ],
            loss=CrossEntropy(targets="targets"),
        )
        self.assertEqual(model, ModelSpec.from_dict(model.to_dict()))
        compiled = model.compile(backward=True)
        # Only tok_emb and norm_f_w exist (no duplicate lm_head parameter)
        self.assertEqual(compiled.parameters, ("tok_emb", "norm_f_w"))
        self.assertIn("tok_emb", compiled.tape.gradients)

    def test_train_cli_distribution_flag_routing_and_local_execution(self):
        from unittest.mock import patch

        from ygaraty.training.__main__ import main as train_main

        with patch("ygaraty.training.native_cli.main_diloco", return_value=0) as m_diloco:
            rc = train_main(
                ["--recipe", "recipes/causal_lm_tiny.json", "--distribution", "diloco", "--rounds", "1"]
            )
            self.assertEqual(rc, 0)
            m_diloco.assert_called_once_with(
                ["--recipe", "recipes/causal_lm_tiny.json", "--rounds", "1"]
            )

        with patch("ygaraty.training.native_cli.main_pipeline", return_value=0) as m_pipe:
            rc = train_main(
                ["--recipe", "recipes/causal_lm_100m.json", "--distribution=pipeline", "--stage", "0"]
            )
            self.assertEqual(rc, 0)
            m_pipe.assert_called_once_with(
                ["--recipe", "recipes/causal_lm_100m.json", "--stage", "0"]
            )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mlp.json"
            p.write_text(
                json.dumps(
                    {
                        "name": "tiny-local-mlp",
                        "inputs": {
                            "x": {"dtype": "float32", "shape": [2, 4]},
                            "targets": {"dtype": "float32", "shape": [2, 2]},
                        },
                        "layers": [
                            {"op": "linear", "out": 4, "bias": True, "name": "fc0"},
                            {"op": "relu"},
                            {"op": "linear", "out": 2, "bias": True, "name": "fc1"},
                        ],
                        "loss": {"op": "mse", "targets": "targets"},
                        "optimizer": {"kind": "sgd", "lr": 0.01},
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = train_main(
                    ["--recipe", str(p), "--distribution", "local", "--rounds", "1", "--local-steps", "2"]
                )
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertEqual(res["model"], "tiny-local-mlp")
            self.assertEqual(res["distribution"], "local")
            self.assertEqual(len(res["losses"]), 2)




if __name__ == "__main__":
    unittest.main()
