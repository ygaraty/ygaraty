"""Tests for standard ygaraty launch / contribute CLI integration with Qwen4."""

import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ygaraty import cli
from ygaraty.backends.webgpu import contributors, launch


class Qwen4StandardCliTests(unittest.TestCase):
    def test_top_level_cli_does_not_expose_qwen4_subcommand(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["--help"])
        self.assertEqual(rc, 0)
        self.assertNotIn("  qwen4", buf.getvalue())

    def test_launch_parser_accepts_positional_qwen4_model(self):
        p = launch.add_parser(argparse.ArgumentParser().add_subparsers())
        args = p.parse_args(
            ["qwen4-35B-A3B", "--port", "18888", "--warmup", "--mtp-drafts", "2"]
        )
        self.assertEqual(args.model_pos, "qwen4-35B-A3B")
        self.assertEqual(args.port, 18888)
        self.assertTrue(args.warmup)
        self.assertEqual(args.mtp_drafts, 2)
        self.assertIsNone(args.contributors)

    def test_contribute_builds_native_qwen4_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gguf = root / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
            lib = root / "libygaraty.dylib"
            cpu = root / "cpu-pool.dylib"
            for path in (gguf, lib, cpu):
                path.write_bytes(b"stub")

            p = contributors.add_parser(
                argparse.ArgumentParser().add_subparsers()
            )
            url = (
                "https://192.0.2.20:18888/qwen4#family=qwen4&key="
                + "a" * 40
            )
            args = p.parse_args(
                [
                    url,
                    "--runtime",
                    "native",
                    "--qwen4-gguf",
                    str(gguf),
                    "--native-library",
                    str(lib),
                    "--cpu-expert-library",
                    str(cpu),
                    "--cpu-expert-threads",
                    "4",
                    "--slot",
                    "1",
                ]
            )
            cmd = contributors.command(args)
            self.assertIn("ygaraty.backends.native.qwen4_contributor", cmd)
            self.assertIn("--slot", cmd)
            self.assertIn("1", cmd)
            self.assertIn("--cpu-expert-threads", cmd)
            self.assertIn("4", cmd)


if __name__ == "__main__":
    unittest.main()
