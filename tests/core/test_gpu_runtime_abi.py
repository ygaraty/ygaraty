"""Verification tests for the unified native GPU runtime ABI (gpu_runtime.h)."""

from __future__ import annotations

import unittest
from pathlib import Path

NATIVE_ROOT = Path(__file__).resolve().parents[2] / "ygaraty" / "backends" / "native"


class UnifiedGpuRuntimeAbiTests(unittest.TestCase):
    def test_gpu_runtime_header_and_all_three_backends_exist(self):
        required = (
            "gpu_runtime.h",
            "gpu_runtime_vulkan.h",
            "gpu_runtime_metal.m",
            "gpu_runtime_vulkan.c",
            "gpu_runtime_hip.hip",
            "agent/packed_metal.m",
            "agent/vulkan_device.cpp",
            "agent/hip_device.hip",
            "training/metal_training.m",
            "training/vulkan_training.c",
            "training/hip_training.hip",
        )
        for rel in required:
            self.assertTrue((NATIVE_ROOT / rel).is_file(), f"Missing {rel}")

    def test_training_and_agent_backends_use_shared_yg_gpu_abi(self):
        consumers = (
            "agent/packed_metal.m",
            "agent/vulkan_device.cpp",
            "agent/hip_device.hip",
            "training/metal_training.m",
            "training/vulkan_training.c",
            "training/hip_training.hip",
        )
        for rel in consumers:
            src = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("gpu_runtime", src, f"{rel} does not include gpu_runtime")
            self.assertIn("yg_gpu_open(", src, f"{rel} does not open device via yg_gpu_open")
            self.assertIn("yg_gpu_close(", src, f"{rel} does not close device via yg_gpu_close")

    def test_training_abi_structs_are_not_duplicated_outside_gpu_runtime_h(self):
        header_src = (NATIVE_ROOT / "gpu_runtime.h").read_text(encoding="utf-8")
        for struct_name in ("YGViewDesc", "YGPointDims", "YGConvDims", "YGTrainOp"):
            self.assertIn(f"}} {struct_name};", header_src)

        for rel in (
            "training/metal_training.m",
            "training/vulkan_training.c",
            "training/hip_training.hip",
        ):
            src = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
            for struct_name in ("YGPointDims", "YGConvDims", "YGTrainOp"):
                self.assertNotIn(
                    f"}} {struct_name};",
                    src,
                    f"Duplicate {struct_name} struct definition found in {rel}",
                )

    def test_all_three_backends_implement_full_yg_gpu_surface(self):
        symbols = (
            "yg_gpu_open(",
            "yg_gpu_close(",
            "yg_gpu_info(",
            "yg_gpu_alloc(",
            "yg_gpu_free(",
            "yg_gpu_size(",
            "yg_gpu_host_ptr(",
            "yg_gpu_upload(",
            "yg_gpu_download(",
            "yg_gpu_sync(",
            "yg_gpu_native_device(",
            "yg_gpu_native_queue(",
            "yg_gpu_native_buffer(",
        )
        for rel in (
            "gpu_runtime_metal.m",
            "gpu_runtime_vulkan.c",
            "gpu_runtime_hip.hip",
        ):
            src = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
            for sym in symbols:
                self.assertIn(sym, src, f"{rel} is missing {sym}")


if __name__ == "__main__":
    unittest.main()
