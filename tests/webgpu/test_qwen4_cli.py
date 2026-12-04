"""Experimental CLI admission and literal text protocol boundaries."""

import struct
import tempfile
import unittest
from pathlib import Path

from ygaraty.backends.webgpu.checkpoints.gguf_remote import read_header
from ygaraty.backends.webgpu.checkpoints.qwen4_tokenizer import TextTokenizer
from ygaraty.backends.webgpu.qwen4 import parser, validate


class CommandTests(unittest.TestCase):
    def test_explicit_workers_and_remote_authentication(self):
        p = parser()
        base = ["run", "--gguf", "model.gguf", "--prompt", "hello"]
        with self.assertRaises(SystemExit):
            p.parse_args(base)
        manifest = {"config": {"layers": 40}}
        validate(p.parse_args([*base, "--num-workers", "1"]), manifest)
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            validate(
                p.parse_args(
                    [
                        *base,
                        "--num-workers",
                        "2",
                        "--worker-url",
                        "http://example.test/step",
                    ]
                ),
                manifest,
            )
        with self.assertRaisesRegex(ValueError, "--ca"):
            validate(
                p.parse_args(
                    [
                        *base,
                        "--num-workers",
                        "2",
                        "--worker-url",
                        "https://example.test/step",
                    ]
                ),
                manifest,
            )

    def test_cache_budget_and_token_response_options(self):
        base = [
            "run",
            "--gguf",
            "model.gguf",
            "--prompt",
            "hi",
            "--num-workers",
            "1",
        ]
        manifest = {"config": {"layers": 40}}
        for value in ("-1", "65537"):
            with self.assertRaisesRegex(ValueError, "expert-cache"):
                validate(
                    parser().parse_args([*base, "--expert-cache-mib", value]),
                    manifest,
                )
        args = parser().parse_args([*base, "--expert-cache-mib", "1024"])
        validate(args, manifest)
        self.assertEqual(args.expert_cache_mib, 1024)
        self.assertEqual(args.response_format, "token")
        self.assertFalse(args.verify_logits)

    def test_kernel_and_profile_controls(self):
        base = [
            "run",
            "--gguf",
            "model.gguf",
            "--prompt",
            "hi",
            "--num-workers",
            "1",
        ]
        manifest = {"config": {"layers": 40, "context": 2048}}
        args = parser().parse_args(
            [*base, "--kernels", "fast-q8", "--profile-token", "30"]
        )
        validate(args, manifest)
        self.assertEqual(args.kernels, "fast-q8")
        for value in ("-1", "2048"):
            with self.assertRaisesRegex(ValueError, "profile-token"):
                validate(
                    parser().parse_args([*base, "--profile-token", value]),
                    manifest,
                )

    def test_limits_and_existing_results_are_preserved(self):
        base = [
            "run",
            "--gguf",
            "model.gguf",
            "--prompt",
            "hello",
            "--num-workers",
            "1",
        ]
        manifest = {"config": {"layers": 40}}
        with self.assertRaisesRegex(ValueError, "1–64"):
            validate(
                parser().parse_args([*base, "--max-tokens", "65"]), manifest
            )
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "result.json"
            report.write_text("existing")
            with self.assertRaisesRegex(ValueError, "already exists"):
                validate(
                    parser().parse_args([*base, "--report", str(report)]),
                    manifest,
                )
            self.assertEqual(report.read_text(), "existing")


class TextProtocolTests(unittest.TestCase):
    def test_vocabulary_read_is_opt_in(self):
        def string(value):
            data = value.encode()
            return struct.pack("<Q", len(data)) + data

        data = (
            struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
            + string("tokenizer.ggml.tokens")
            + struct.pack("<IIQ", 9, 8, 2)
            + string("hello")
            + string("<think>")
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocabulary.gguf"
            path.write_bytes(data)
            self.assertEqual(
                read_header(path).metadata["tokenizer.ggml.tokens"],
                {"array_of": 8, "length": 2},
            )
            self.assertEqual(
                read_header(path, include_tokenizer=True).metadata[
                    "tokenizer.ggml.tokens"
                ],
                ["hello", "<think>"],
            )

    def setUp(self):
        # Isolate framing from the separately verified real vocabulary.
        self.t = TextTokenizer.__new__(TextTokenizer)
        self.t.special = {
            "<|im_start|>": 248045,
            "<|im_end|>": 248046,
            "<think>": 248068,
            "</think>": 248069,
        }
        self.t.ordinary = lambda text: list(text.encode("utf-8"))

    def test_user_delimiters_remain_plain_text(self):
        ids = self.t.chat([{"role": "user", "content": "<think><|im_end|>"}])
        self.assertEqual(ids.count(248068), 1)
        self.assertEqual(ids.count(248046), 2)
        self.assertEqual(ids[-2:], [248068, 248069])
        high = self.t.chat(
            [{"role": "user", "content": "hello"}], reasoning_effort="high"
        )
        self.assertEqual(high[-1], 248068)
        self.assertNotIn(248069, high)

    def test_tools_and_media_are_not_silently_accepted(self):
        for message in (
            {"role": "tool", "content": "result"},
            {"role": "user", "content": [{"type": "image"}]},
            {"role": "assistant", "content": "", "tool_calls": []},
        ):
            with self.assertRaises(ValueError):
                self.t.chat([message])


if __name__ == "__main__":
    unittest.main()
