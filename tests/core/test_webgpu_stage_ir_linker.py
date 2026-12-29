"""Tests for target='webgpu' WGSL StageIR v2 linking and unified workload routing."""

from __future__ import annotations

import unittest

from ygaraty.backends.webgpu.distribution import compile_webgpu_stage_ir
from ygaraty.compiler.stage_ir.kernel_registry import (
    KERNEL_REGISTRY,
    WGSL_KERNEL_FILES,
    WGSL_PACKED_DIR,
    link_stage_image,
    resolve_kernel,
)
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
from ygaraty.compiler.stage_ir.stage_ir import validate_stage_image
from ygaraty.models.qwen.qwen4_tape import build_qwen4_tape
from ygaraty.serving.workload_registry import list_workloads, resolve_tape_builder


class WebGpuStageIrLinkerTests(unittest.TestCase):
    def test_wgsl_kernel_files_exist_on_disk(self):
        self.assertGreaterEqual(len(WGSL_KERNEL_FILES), 15)
        for kernel_id, fname in WGSL_KERNEL_FILES.items():
            self.assertIn(kernel_id, KERNEL_REGISTRY)
            path = WGSL_PACKED_DIR / fname
            self.assertTrue(path.is_file(), f"Missing WGSL shader {path} for {kernel_id}")

    def test_resolve_kernel_webgpu(self):
        desc = resolve_kernel("rms_norm", target="webgpu", spec_constants={"D": 256})
        self.assertEqual(desc["kernel"], "rms_norm")
        self.assertEqual(desc["entry"], "main")
        self.assertEqual(desc["sourceFile"], "norm.wgsl")
        self.assertEqual(desc["specConstants"], {"D": 256})
        self.assertEqual(len(desc["sourceSha256"]), 64)
        self.assertEqual(len(desc["cacheKey"]), 24)

    def test_link_stage_image_webgpu_and_compile_webgpu_stage_ir(self):
        manifest = {
            "config": {
                "family": "qwen4",
                "layers": 2,
                "hidden": 256,
                "heads": 4,
                "kv_heads": 2,
                "head_dim": 64,
                "context": 512,
                "hc": 4,
                "experts": 4,
                "top_k": 2,
                "recurrent": [True, False],
                "ple_layers": [],
            },
            "tensors": {
                "token_embd.weight": {
                    "shape": [1024, 256],
                    "dtype": "BF16",
                    "nbytes": 524288,
                    "offset": 0,
                    "shard": 0,
                },
                "output.weight": {
                    "shape": [1024, 256],
                    "dtype": "Q6_K",
                    "nbytes": 262144,
                    "offset": 524288,
                    "shard": 0,
                },
            },
        }
        tape = build_qwen4_tape(manifest, 0, 2)
        ir = lower_tape_to_stage_ir(tape, manifest, first=0, last=2)

        linked = link_stage_image(ir, target="webgpu")
        self.assertEqual(linked["target"], "webgpu-ir-v2")
        self.assertEqual(linked["kernelLibrary"]["backend"], "webgpu")
        self.assertIn("wgslSources", linked)
        self.assertGreater(len(linked["wgslSources"]), 0)
        for fname, src in linked["wgslSources"].items():
            self.assertTrue(fname.endswith(".wgsl"))
            self.assertIn("@compute", src)
        validate_stage_image(linked)

        direct = compile_webgpu_stage_ir(tape, manifest, first=0, last=2)
        self.assertEqual(direct["target"], "webgpu-ir-v2")
        self.assertEqual(set(direct["wgslSources"]), set(linked["wgslSources"]))

    def test_all_registered_workloads_have_resolvable_tape_builders(self):
        workloads = list_workloads()
        self.assertGreaterEqual(len(workloads), 3)
        for entry in workloads:
            builder = resolve_tape_builder(entry.name)
            self.assertTrue(
                callable(builder),
                f"Workload {entry.name!r} missing resolvable tape_builder",
            )


if __name__ == "__main__":
    unittest.main()
