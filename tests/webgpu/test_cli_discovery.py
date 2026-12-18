"""Offline previews, interactive selection and shell candidate lookup."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_memory import bundle

from ygaraty.backends.webgpu import daemon, diagnostics, models_cache
from ygaraty.backends.webgpu.completion import candidates
from ygaraty.cli import main


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.sessions = self.root / "sessions.json"
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "YGARATY_HF_CACHE_DIR": str(self.cache),
                    "HF_HUB_CACHE": str(self.root / "hub"),
                    "YGARATY_SESSIONS_FILE": str(self.sessions),
                    "YGARATY_WORKSPACE_ROOT": str(self.root / "runs"),
                },
            )
        )
        self.enterContext(
            patch.object(
                models_cache,
                "_ygaraty_cache_roots",
                return_value=[("ygaraty-hf", self.cache)],
            )
        )
        self.enterContext(
            patch.object(diagnostics, "_system_ram_gib", return_value=16)
        )
        self.enterContext(
            patch(
                "ygaraty.backends.webgpu.preview._available",
                return_value=50 << 30,
            )
        )
        self.enterContext(
            patch(
                "urllib.request.urlopen", side_effect=AssertionError("network")
            )
        )
        self.enterContext(
            patch(
                "subprocess.Popen", side_effect=AssertionError("child process")
            )
        )

    def invoke(self, *args, tty=False, answers=(), code=0):
        with (
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()) as err,
            patch("sys.stdin.isatty", return_value=tty),
            patch.object(out, "isatty", return_value=tty),
            patch("builtins.input", side_effect=answers),
        ):
            try:
                result = main(list(args))
            except SystemExit as exc:
                result = exc.code
        self.assertEqual(result, code, err.getvalue())
        return out.getvalue()

    def test_remote_session_kept_separate_from_default_gguf_run(self):
        model = "qwen3.5-0.8b"
        old = self.root.resolve() / "runs" / model / "1-workers"
        new = old.with_name("1-workers-gguf")
        (old / "remote-model").mkdir(parents=True)
        marker = old / "remote-model" / "bundle.json"
        marker.write_text("original")
        args = ["run", model, "--dry-run", "--json"]
        self.assertEqual(json.loads(self.invoke(*args))["workspace"], str(new))
        explicit = self.invoke(*args, "--workspace", str(old))
        self.assertEqual(json.loads(explicit)["workspace"], str(old))
        self.assertFalse(new.exists())
        self.assertEqual(marker.read_text(), "original")
        (old / "bootstrap.json").write_text("{}")
        self.assertEqual(json.loads(self.invoke(*args))["workspace"], str(old))

    def test_preview_precedes_all_launch_side_effects(self):
        for command in ("run", "launch", "serve"):
            extra = (
                [] if command == "serve" else ["--bg", "--open-chat", "--lan"]
            )
            data = json.loads(
                self.invoke(
                    command,
                    "--model",
                    "s5-nano",
                    "--workers",
                    "2",
                    "--save-config",
                    "--dry-run",
                    "--json",
                    *extra,
                )
            )
            self.assertTrue(data["dry_run"])
            self.assertEqual(data["workers"], 2)
            self.assertGreater(data["download_bytes"], 0)
            self.assertGreater(data["estimated_ram_bytes"], 0)
            self.assertGreater(data["free_disk_bytes"], 0)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_context_and_saved_defaults(self):
        config = self.root / "settings.toml"
        config.write_text('model = "s5-nano"\ncontext = 8192\nslots = 2\n')
        data = json.loads(
            self.invoke(
                "run",
                "--config",
                str(config),
                "--dry-run",
                "--json",
                "--slots",
                "3",
                tty=True,
            )
        )
        self.assertEqual((data["context"], data["slots"]), (8192, 3))
        self.assertEqual(data["model"], "s5-nano")
        self.assertEqual(list(self.root.iterdir()), [config])

    def test_picker_invalid_input_cancel_and_noninteractive(self):
        text = self.invoke(
            "run", "--dry-run", tty=True, answers=["0", "s5-nano"]
        )
        self.assertIn("Choose a number", text)
        self.assertIn("suggested", text)
        self.assertIn("Preview · s5-nano", text)
        for cancel in ("q", EOFError(), KeyboardInterrupt()):
            self.invoke("run", tty=True, answers=[cancel])
        self.invoke("run", code=1)
        self.assertIn(
            "error",
            json.loads(
                self.invoke("run", "--dry-run", "--json", tty=True, code=1)
            ),
        )
        self.assertEqual(list(self.root.iterdir()), [])

    def test_picker_passes_model_to_detached_child(self):
        with patch.object(daemon, "start_background", return_value=0) as start:
            self.invoke("run", "--bg", tty=True, answers=["2"])
        argv, args = start.call_args.args
        self.assertEqual(args.model, "qwen3.5-2b")
        self.assertEqual(argv[-2:], ["--model", "qwen3.5-2b"])

    def test_cached_registered_and_custom_models(self):
        folder = self.cache / "maritaca-ai--S5-nano-GGUF"
        folder.mkdir(parents=True)
        (folder / "S5-nano-Q4_K_M.gguf").write_bytes(b"demo")
        custom = self.cache / "my-other-model"
        custom.mkdir()
        (custom / "Other-Q8_0.gguf").write_bytes(b"other")
        text = self.invoke("run", "--dry-run", tty=True, answers=["2"])
        self.assertIn("Other-Q8_0", text)
        self.assertIn("cached", text)
        data = json.loads(self.invoke("run", "s5-nano", "--dry-run", "--json"))
        self.assertEqual(data["download_bytes"], 0)
        self.assertEqual(data["weights_bytes"], 4)
        self.assertIn("my-other-model", candidates(["my-", "rm"]))

    def test_unregistered_source_does_not_invent_download_size(self):
        for args in (["org/demo:Q8_0"], ["s5-nano", "--quant", "F16"]):
            data = json.loads(self.invoke("run", *args, "--dry-run", "--json"))
            self.assertIsNone(data["download_bytes"])
            self.assertIsNone(data["estimated_ram_bytes"])

    def test_bundle_uses_stage_memory_and_count(self):
        path = self.root / "bundle.json"
        path.write_text(json.dumps(bundle()))
        data = json.loads(
            self.invoke(
                "serve",
                "--bundle",
                str(path),
                "--model",
                "local",
                "--dry-run",
                "--json",
            )
        )
        self.assertEqual(data["workers"], 2)
        self.assertEqual(
            sum(data["worker_ram_bytes"]), data["estimated_ram_bytes"]
        )
        self.assertEqual(data["download_bytes"], 0)

    def test_splits_change_worker_estimates(self):
        plan = json.loads(
            self.invoke(
                "launch",
                "s5-nano",
                "--workers",
                "2",
                "--splits",
                "0,8,32",
                "--dry-run",
                "--json",
            )
        )
        self.assertEqual(plan["layer_boundaries"], [0, 8, 32])
        first, second = plan["worker_ram_bytes"]
        self.assertLess(first, second)

    def test_bad_inputs_and_disk_warning(self):
        for args in (
            ["s5-nan"],
            ["s5-nano", "--workers", "0"],
            ["qwen4-35b-a3b", "--slots", "3"],
            ["s5-nano", "--splits", "1,2"],
        ):
            data = json.loads(
                self.invoke("run", *args, "--dry-run", "--json", code=1)
            )
            self.assertIn("error", data)
        with patch(
            "ygaraty.backends.webgpu.preview._available", return_value=1
        ):
            self.assertIn(
                "Insufficient", self.invoke("run", "s5-nano", "--dry-run")
            )

    def test_parser_based_candidates(self):
        for words, expected in [
            (["la"], "launch"),
            (["--dr", "run"], "--dry-run"),
            (["--co", "models", "info"], "--context"),
            (["s5", "serve", "--model"], "s5-nano"),
            (["qwen", "models", "info"], "qwen3.5-9b"),
            (["me", "run", "--backend"], "metal"),
            (["--tex", "compile"], "--text"),
            (["--wo", "toba"], "--workspace"),
            (["--ref", "update"], "--ref"),
            (["--rou", "train", "serve"], "--rounds"),
        ]:
            self.assertIn(expected, candidates(words))
        for shell in ("bash", "zsh", "fish"):
            self.assertIn(
                "ygaraty _complete", self.invoke("completion", shell)
            )

    def test_session_candidates_only_expose_live_ids(self):
        self.sessions.write_text(
            json.dumps(
                {
                    "live-8765": {
                        "pid": os.getpid(),
                        "chat_url": "private-key",
                    },
                    "stale": {"pid": 0},
                    "unsafe;name": {"pid": os.getpid()},
                }
            )
        )
        original = self.sessions.read_bytes()
        for command in ("stop", "logs", "open", "connect"):
            self.assertEqual(candidates(["", command]), ["live-8765"])
        self.assertEqual(self.sessions.read_bytes(), original)
