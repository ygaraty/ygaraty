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


if __name__ == "__main__":
    unittest.main()
