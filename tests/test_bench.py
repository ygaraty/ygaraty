"""Unit tests for the Ygaraty kernel profiler and reproducible benchmark harness."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ygaraty.bench import (
    FIXTURE_REGISTRY,
    collect_environment,
    compare_reports,
    format_compare_markdown,
    format_compare_table,
    format_markdown,
    format_table,
    get_fixture,
    list_fixtures,
    make_deterministic_png,
)
from ygaraty.bench.cli import main as bench_main


class BenchHarnessTests(unittest.TestCase):
    def test_fixture_registry_and_builders(self):
        self.assertGreaterEqual(len(FIXTURE_REGISTRY), 15)
        kernel_fxs = list_fixtures(suite="kernels")
        vision_fxs = list_fixtures(suite="vision")
        self.assertGreaterEqual(len(kernel_fxs), 10)
        self.assertGreaterEqual(len(vision_fxs), 3)

        # Verify every kernel fixture builds deterministic buffers and positive roofline counts.
        for fx in kernel_fxs:
            self.assertIsNotNone(fx.builder)
            spec = fx.builder()
            self.assertGreater(spec.bytes_moved, 0)
            self.assertGreater(spec.flops, 0)
            self.assertGreater(len(spec.buffers), 0)
            self.assertEqual(len(spec.grid), 3)
            self.assertEqual(len(spec.threads), 3)

        with self.assertRaises(KeyError):
            get_fixture("does_not_exist")

    def test_deterministic_png_fixture(self):
        a = make_deterministic_png(64, 48, seed=42)
        b = make_deterministic_png(64, 48, seed=42)
        self.assertEqual(a, b)
        self.assertTrue(a.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_compare_reports_and_formatters(self):
        env = collect_environment(gpu_name="Test GPU")
        self.assertEqual(env["gpu"], "Test GPU")
        self.assertIn("timestamp_utc", env)

        base = {
            "schema": 1,
            "suite": "kernels",
            "environment": env,
            "results": [
                {
                    "fixture": "vision_bidir_attn_1024",
                    "kernel": "vision_bidir_attn",
                    "median_ms": 100.0,
                    "min_ms": 98.0,
                    "gb_s": 0.2,
                    "gflops": 40.0,
                },
                {
                    "fixture": "gemv_q4k_2560x9216",
                    "kernel": "q4k_down_res",
                    "median_ms": 1.0,
                    "min_ms": 0.9,
                    "gb_s": 20.0,
                    "gflops": 60.0,
                },
            ],
        }
        cand = {
            "schema": 1,
            "suite": "kernels",
            "environment": env,
            "results": [
                {
                    "fixture": "vision_bidir_attn_1024",
                    "kernel": "vision_bidir_attn",
                    "median_ms": 25.0,
                    "min_ms": 24.5,
                    "gb_s": 0.8,
                    "gflops": 160.0,
                },
                {
                    "fixture": "gemv_q4k_2560x9216",
                    "kernel": "q4k_down_res",
                    "median_ms": 1.0,
                    "min_ms": 0.9,
                    "gb_s": 20.0,
                    "gflops": 60.0,
                },
            ],
        }
        diff = compare_reports(base, cand)
        self.assertEqual(len(diff["rows"]), 2)
        self.assertAlmostEqual(diff["rows"][0]["speedup"], 4.0, places=3)
        self.assertAlmostEqual(diff["rows"][0]["delta_pct"], -75.0, places=2)

        self.assertIn("vision_bidir_attn_1024", format_table(base))
        self.assertIn("| `vision_bidir_attn_1024` |", format_markdown(base))
        self.assertIn("4.00x", format_compare_table(diff))
        self.assertIn("**4.00×**", format_compare_markdown(diff))

        vis_report = {
            "schema": 1,
            "suite": "vision",
            "mmproj": "mmproj-BF16.gguf",
            "config": {"layers": 24, "hidden": 1024, "intermediate": 4096, "heads": 16, "projection_dim": 2560},
            "environment": env,
            "results": [
                {
                    "fixture": "vision_128x128",
                    "width": 128,
                    "height": 128,
                    "n_patches": 64,
                    "n_tokens": 16,
                    "batched_gpu_ms": 40.5,
                    "batched_gpu_min_ms": 39.8,
                    "profiled_sum_ms": 41.2,
                    "dispatches": 148,
                    "kernels": [
                        {"kernel": "vision_bf16_gemm", "calls": 98, "total_ms": 30.0, "avg_us": 306.1, "pct": 72.8},
                        {"kernel": "vision_bidir_attn", "calls": 24, "total_ms": 8.0, "avg_us": 333.3, "pct": 19.4},
                    ],
                }
            ],
        }
        self.assertIn("vision_bf16_gemm", format_table(vis_report))
        self.assertIn("72.8%", format_markdown(vis_report))

    def test_cli_list_and_compare(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = bench_main(["list", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(any(row["name"] == "gemv_q4k_2560x9216" for row in data))
        self.assertTrue(any(row["name"] == "vision_bidir_attn_1024" for row in data))

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "base.json"
            p2 = Path(td) / "cand.json"
            report = {
                "schema": 1,
                "suite": "kernels",
                "results": [{"fixture": "vision_gelu_1024", "median_ms": 1.0}],
            }
            p1.write_text(json.dumps(report), encoding="utf-8")
            report2 = {
                "schema": 1,
                "suite": "kernels",
                "results": [{"fixture": "vision_gelu_1024", "median_ms": 0.5}],
            }
            p2.write_text(json.dumps(report2), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = bench_main(["compare", str(p1), str(p2), "--markdown"])
            self.assertEqual(rc2, 0)
            self.assertIn("**2.00×**", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
