"""Tests for Part A: content-addressed worker weight cache, local GGUF auto-discovery, and pull --remote."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.native.auto_agent import _find_local_gguf_for_recipe
from ygaraty.backends.webgpu import cache_peer, models_cache


class WorkerWeightCacheTests(unittest.TestCase):
    def test_cache_peer_recognizes_blobs_root_and_eligibility(self):
        sha = "a" * 64
        with tempfile.TemporaryDirectory() as td:
            blob_dir = Path(td) / "blobs"
            with patch.dict(os.environ, {"YGARATY_BLOB_CACHE_DIR": str(blob_dir)}):
                roots = cache_peer.roots()
                self.assertEqual(roots["blobs"], blob_dir)
        self.assertTrue(cache_peer.eligible("blobs", Path(f"{sha}.bin")))
        self.assertTrue(cache_peer.eligible("blobs", Path(f"{sha}.part")))
        self.assertTrue(cache_peer.eligible("blobs", Path(f"{sha}.12345.part")))
        self.assertFalse(cache_peer.eligible("blobs", Path("not-a-hash.bin")))
        self.assertFalse(cache_peer.eligible("blobs", Path(f"sub/{sha}.bin")))

    def test_find_local_gguf_for_recipe_matches_tensor_sha256(self):
        payload = b"norm-weight-tensor-bytes-for-test" * 4
        sha = hashlib.sha256(payload).hexdigest()
        recipe = {
            "stage": {
                "manifest": {
                    "layers": [
                        {
                            "index": 0,
                            "tensors": {
                                "attn_norm.weight": {"file": "w0.bin"},
                            },
                        }
                    ]
                }
            },
            "files": {
                "w0.bin": {"length": len(payload), "sha256": sha},
            },
        }

        class _FakeTensor:
            def __init__(self, offset: int, nbytes: int):
                self.offset = offset
                self.nbytes = nbytes

        class _FakeHeader:
            def __init__(self, tensors):
                self.tensors = tensors

        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "hf" / "org--Model-GGUF"
            hf_dir.mkdir(parents=True)
            wrong = hf_dir / "other.gguf"
            wrong.write_bytes(b"\x00" * 64 + b"X" * len(payload))
            mmproj = hf_dir / "mmproj-BF16.gguf"
            mmproj.write_bytes(b"\x00" * 64 + payload)
            good = hf_dir / "Model-Q4_K_M.gguf"
            good.write_bytes(b"\x00" * 64 + payload)

            def fake_read_header(path: Path):
                return _FakeHeader({"blk.0.attn_norm.weight": _FakeTensor(64, len(payload))})

            with (
                patch.dict(os.environ, {"YGARATY_HF_CACHE_DIR": str(Path(td) / "hf")}),
                patch("ygaraty.backends.webgpu.checkpoints.gguf_remote.read_header", side_effect=fake_read_header),
            ):
                matched = _find_local_gguf_for_recipe(recipe)
            self.assertEqual(matched, str(good.resolve()))

    def test_pull_parser_accepts_remote_flag(self):
        root = argparse.ArgumentParser()
        sub = root.add_subparsers(dest="cmd")
        models_cache.add_parsers(sub)
        ns = root.parse_args(["pull", "s5-nano", "--remote", "m5", "--quant", "Q4_K_M"])
        self.assertEqual(ns.model, "s5-nano")
        self.assertEqual(ns.remote, "m5")
        self.assertEqual(ns.quant, "Q4_K_M")


if __name__ == "__main__":
    unittest.main()
