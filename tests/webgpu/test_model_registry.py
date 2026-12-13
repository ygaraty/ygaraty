"""The committed models.toml: strict parsing and the derived presets."""

import tomllib
import unittest
from importlib.resources import files
from pathlib import Path

from ygaraty.backends.webgpu import model_registry
from ygaraty.backends.webgpu.bootstrap import PROFILES


def raw():
    text = files(model_registry.__package__).joinpath("models.toml").read_text()
    return tomllib.loads(text)


class ModelRegistryTests(unittest.TestCase):
    def test_committed_file_parses_and_feeds_presets(self):
        registry = model_registry.load()
        self.assertEqual(set(PROFILES), set(registry.models))
        self.assertTrue(all(record.hf for record in model_registry.load().models.values()))
        self.assertEqual(model_registry.load().models["s5-nano"].hf.repo, "maritaca-ai/S5-nano-GGUF")

    def test_evidence_paths_resolve(self):
        root = Path(__file__).resolve().parents[2]
        for record in model_registry.load().models.values():
            with self.subTest(model=record.model_id):
                self.assertTrue((root / record.evidence).is_file(), record.evidence)

    def test_unknown_or_missing_keys_are_rejected(self):
        data = raw()
        data["models"]["s5-nano"]["surprise"] = 1
        with self.assertRaisesRegex(ValueError, "s5-nano"):
            model_registry.parse(data)
        data = raw()
        del data["models"]["s5-nano"]["hf"]["repo"]
        with self.assertRaisesRegex(ValueError, "hf"):
            model_registry.parse(data)
        data = raw()
        data["kaa"] = {}
        with self.assertRaisesRegex(ValueError, "schema"):
            model_registry.parse(data)

    def test_bounds(self):
        data = raw()
        data["models"]["s5-nano"]["splits"] = [0, 16]
        with self.assertRaisesRegex(ValueError, "splits"):
            model_registry.parse(data)
        data = raw()
        data["bundle_base"] = "http://example.org"
        with self.assertRaisesRegex(ValueError, "schema"):
            model_registry.parse(data)



if __name__ == "__main__":
    unittest.main()
