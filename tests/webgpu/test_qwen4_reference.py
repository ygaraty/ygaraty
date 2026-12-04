"""Independent llama.cpp golden and stage/history regression tests."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ygaraty.backends.webgpu.checkpoints import families
from ygaraty.backends.webgpu.checkpoints.qwen4_gguf import (
    Model,
    StageReference,
)


@unittest.skipUnless(
    importlib.util.find_spec("gguf"), "requires prepare extra"
)
class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "fixture.gguf"
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "qwen4_fixture", root / "tests/webgpu/fixtures/qwen4/generate.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.write_fixture(cls.path)
        cls.golden = json.loads(
            (root / "tests/webgpu/fixtures/qwen4/tiny-logits.json").read_text()
        )

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_llama_cpu_logits(self):
        with Model(self.path) as model:
            hidden = StageReference(model)(self.golden["tokens"])
            actual = model.logits(hidden[-1:])[0]
            expected = np.asarray(self.golden["logits"], np.float32)
            self.assertEqual(int(actual.argmax()), int(expected.argmax()))
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

    def test_incremental_and_partitioned_state(self):
        with Model(self.path) as model:
            tokens = self.golden["tokens"]
            full = StageReference(model)(tokens)
            stage = StageReference(model)
            incremental = np.concatenate([stage([t]) for t in tokens])
            np.testing.assert_allclose(incremental, full, rtol=2e-5, atol=2e-6)
            first, last = (
                StageReference(model, 0, 2),
                StageReference(model, 2, 4),
            )
            np.testing.assert_array_equal(last(tokens, first(tokens)), full)

    def test_limits_fail_before_computation(self):
        with Model(self.path) as model:
            with self.assertRaisesRegex(ValueError, "bounded PLE"):
                model.weight("per_layer_token_embd.weight")
            with self.assertRaisesRegex(ValueError, "Select one expert"):
                model.weight("blk.0.ffn_gate_exps.weight")
            with self.assertRaisesRegex(ValueError, "total tokens"):
                StageReference(model)([1] * 129)
            with self.assertRaisesRegex(ValueError, "four residual streams"):
                StageReference(model, 2, 4)([1])


class FamilyTests(unittest.TestCase):
    def test_qwen4_cannot_fall_through_to_qwen35(self):
        family = families.detect(
            {
                "model_type": "qwen4_moe",
                "text_config": {"linear_num_value_heads": 32},
            }
        )
        self.assertEqual(family.name, "qwen4")
        self.assertTrue(
            any(f["level"] == "error" for f in family.check({}, None))
        )


if __name__ == "__main__":
    unittest.main()
