"""Resource estimates use the worker's cache, storage volumes and memory."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from ygaraty.backends.native.qwen4_native_host import NativeStageFFI
from ygaraty.backends.native.qwen4_session import Session
from ygaraty.backends.webgpu import catalog, remotes
from ygaraty.backends.webgpu.terminal_chat import worker_line


class RemoteResourcesTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            coordinator="remote", model="qwen3.5-0.8b", quant=None,
            remote_model=None, context=None, slots=1,
        )
        self.report = dict(free_bytes=800 << 20, available_gib=0.25)

    def estimate(self, **overrides):
        with redirect_stdout(io.StringIO()) as out:
            remotes.remote_resources(self.args, self.report | overrides, "workspace", None)
        return out.getvalue()

    def test_shared_and_separate_storage(self):
        self.assertIn("exceeds free space", self.estimate())
        self.assertNotIn("exceeds free space", self.estimate(
            shared_disk=False, cache_free_bytes=700 << 20))
        self.assertIn("exceeds free space", self.estimate(
            shared_disk=False, cache_free_bytes=100 << 20))
        self.assertIn("may not fit", self.estimate())
        self.assertNotIn("may not fit", self.estimate(available_gib=8))

    def test_cached_quant_and_prepared_workspace(self):
        cache = [dict(name="unsloth/Qwen3.5-0.8B-GGUF", quants=["Q4_K_M"])]
        text = self.estimate(cached=cache, prepared=["workspace"])
        self.assertIn("0.00 GiB download", text)
        self.assertIn("0.00 GiB preparation", text)
        cache[0]["quants"] = ["Q8_0"]
        self.assertIn("exceeds free space", self.estimate(cached=cache))
        self.args.quant = "Q8_0"
        self.assertEqual(self.estimate(), "")

    def test_auto_quant_prefers_complete_worker_weights_offline(self):
        cache = [dict(name="unsloth/Qwen3.5-0.8B-GGUF", quants=["Q8_0", "Q4_K_M"],
                      quant_bytes={"Q8_0": 2 << 30, "Q4_K_M": 512 << 20})]
        def choose(limit):
            return catalog.auto_quant(self.args.model, limit, offline=True,
                                      registry_only=True, worker_cache=cache)

        self.assertEqual(choose(4), "Q8_0")
        self.assertEqual(choose(2), "Q4_K_M")
        self.args.quant = "Q8_0"
        text = self.estimate(cached=cache)
        self.assertIn("0.00 GiB download", text)
        self.assertIn("2.20 GiB preparation", text)
        self.assertIn("may not fit", text)

    def test_explicit_worker_path_and_other_local_inputs(self):
        self.args.remote_model = "/weights/model.gguf"
        self.assertEqual(self.estimate(), "")
        self.args.remote_model = None
        self.args.coordinator = "local"
        self.assertEqual(self.estimate(), "")

    def test_memory_counter_and_budget_are_distinct(self):
        stage = NativeStageFFI.__new__(NativeStageFFI)
        stage._allocated = None
        self.assertEqual(stage.allocated_bytes(), 0)
        stage._handle = 1
        stage._allocated = lambda handle: 12 << 30
        manifest = dict(config=dict(layers=40, context=2048),
                        tensors={"token_embd.weight": {"shape": [248320, 4]}})
        session = Session(manifest, "model", None, 1, 40, "a"*32, "b"*32)
        session.join(dict(slot=0, identity="model", executor="c-wgpu",
                          capabilities=dict(backend="metal", memory_budget_bytes=18 << 30)))
        worker = session.chat_status()["details"]["workers"][0]
        self.assertIn("18.00 GiB worker budget", worker_line(worker))
        self.assertNotIn("peak", worker_line(worker))
        session.slots[0].gpu_peak_bytes = stage.allocated_bytes()
        for worker in (session.status()["workers"][0], session.chat_status()["details"]["workers"][0]):
            self.assertEqual(worker["backend"], "metal")
            self.assertIn("12.00 GiB peak GPU allocation", worker_line(worker))
            self.assertNotIn("budget", worker_line(worker))
