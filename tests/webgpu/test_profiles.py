"""Saved launch settings are isolated from session credentials and execution flags."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.webgpu import (
    cli,
    completion,
    daemon,
    managed,
    profiles,
    remotes,
)


class ProfilesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(
            patch.dict(
                os.environ,
                XDG_CONFIG_HOME=temp.name,
                YGARATY_SESSIONS_FILE=str(self.root / "sessions.json"),
                YGARATY_WORKSPACE_ROOT=str(self.root / "runs"),
            )
        )
        self.enterContext(
            patch.object(remotes, "probe", side_effect=AssertionError)
        )
        self.enterContext(patch.object(daemon, "_is_alive", return_value=True))
        self.enterContext(
            patch.object(daemon, "_identity", return_value="verified")
        )
        self.invoke("remote", "add", "studio", "alice@host")
        self.invoke("remote", "add", "linux", "other-host")

    def invoke(self, *args, fail=False):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(out):
            if fail:
                with self.assertRaises(SystemExit) as exc:
                    cli.main(list(args))
                self.assertNotEqual(exc.exception.code, 0)
            else:
                self.assertEqual(cli.main(list(args)), 0)
        return out.getvalue()

    def test_from_session_drops_credentials_and_runtime_options(self):
        daemon.register_session(
            dict(
                id="coding",
                pid=1345,
                port=8765,
                model="qwen3.5-0.8b",
                workspace="/private/workspace",
                chat_url="http://localhost/chat#key=private-value",
                remote="studio",
                restart=dict(
                    argv=[
                        "run",
                        "qwen3.5-0.8B",
                        "--mode",
                        "vision",
                        "--remote",
                        "studio",
                        "--name",
                        "coding",
                        "--wait",
                        "--port",
                        "8765",
                        "--generate",
                        "1024",
                        "--download-to-internal",
                    ]
                ),
            )
        )
        self.invoke("profile", "save", "coding")
        self.invoke(
            "profile",
            "save",
            "larger",
            "--from",
            "8765",
            "--context",
            "8192",
            "--slots",
            "2",
        )
        row = json.loads(self.invoke("profile", "list", "--json"))["larger"]
        self.assertEqual(row["model"], "qwen3.5-0.8b")
        self.assertEqual(row["remote"], ["studio"])
        self.assertEqual(
            (row["mode"], row["slots"], row["generate"]), ("vision", 2, 1024)
        )
        path = profiles.path_for("coding")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        for value in (
            "private-value",
            "workspace",
            "alice",
            "8765",
            "coding",
            "download_to_internal",
            "wait",
        ):
            self.assertNotIn(value, path.read_text())

    def test_override_precedence_and_worker_replacement(self):
        self.invoke(
            "profile",
            "save",
            "pair",
            "qwen3.8-27b",
            "--remote",
            "studio",
            "--remote",
            "linux",
            "--generate",
            "1024",
            "--context",
            "8192",
            "--quant",
            "Q4_K_M",
        )
        config = self.root / "settings.toml"
        config.write_text('context = 2048\nremote = ["studio"]\nslots = 2\n')
        with patch.object(managed, "run", return_value=0) as run:
            self.invoke(
                "run",
                "@pair",
                "--config",
                str(config),
                "--remote=linux",
                "--backend",
                "vulkan",
                "--max-tokens",
                "512",
                "--name",
                "test",
            )
            argv, args = run.call_args.args[:2]
            self.assertEqual(args.remote, ["linux"])
            self.assertEqual(
                (args.context, args.generate, args.backend, args.slots),
                (8192, 512, "vulkan", 1),
            )
            self.assertNotIn("@pair", argv)
            self.invoke("switch", "test", "@pair", "--context", "4096")
            _, args, _, switching, target = run.call_args.args
            self.assertEqual(args.remote, ["studio", "linux"])
            self.assertEqual(
                (args.context, args.generate, args.quant),
                (4096, 1024, "Q4_K_M"),
            )
            self.assertEqual((switching, target), (True, "test"))

    def test_background_restart_pins_profile_even_after_edit(self):
        self.invoke(
            "profile",
            "save",
            "small",
            "qwen3.5-0.8b",
            "--context",
            "8192",
            "--mode",
            "text",
        )
        with (
            patch.object(daemon.subprocess, "Popen") as start,
            patch("socket.socket"),
            patch.object(managed, "local_plan"),
        ):
            start.return_value.pid = 3305
            start.return_value.wait.side_effect = subprocess.TimeoutExpired(
                "test", 0.5
            )
            self.invoke(
                "run", "@small", "--name", "active", "--generate", "256"
            )
        self.invoke("profile", "save", "small", "s5-nano", "--replace")
        recipe = daemon.load_sessions()["active"]["restart"]
        self.assertNotIn("@small", recipe["argv"])
        self.assertIn("qwen3.5-0.8b", recipe["argv"])
        self.invoke("profile", "save", "original", "--from", "active")
        data = json.loads(self.invoke("profile", "list", "--json"))
        self.assertEqual(data["small"]["model"], "s5-nano")
        self.assertEqual(data["original"]["generate"], 256)
        self.assertEqual(data["original"]["context"], 8192)

    def test_missing_remote_and_completion_are_offline(self):
        self.invoke(
            "profile",
            "save",
            "lab",
            "--model",
            "s5-nano",
            "--remote",
            "studio",
        )
        self.assertEqual(completion.candidates(["@l", "run"]), ["@lab"])
        self.assertEqual(
            completion.candidates(["@", "switch", "test"]), ["@lab"]
        )
        with patch.object(remotes, "profiles", return_value={}):
            self.assertIn("@lab", self.invoke("profile", "list"))
            self.assertIn(
                "Unknown remote",
                self.invoke("run", "@lab", "--dry-run", fail=True),
            )
        result = json.loads(
            self.invoke(
                "run", "@lab", "--remote", "linux", "--dry-run", "--json"
            )
        )
        self.assertEqual(result["worker"], "linux")

    def test_invalid_profiles_fail_before_launch(self):
        self.assertIn(
            "Unknown profile", self.invoke("run", "@missing", fail=True)
        )
        for args in (
            ["../other", "s5-nano"],
            ["bad", "unknown-id"],
            ["bad", "qwen4", "--slots", "3"],
            ["bad", "s5-nano", "--mode", "vision"],
            ["bad", "s5-nano", "--remote", "unknown"],
            ["bad", "s5-nano", "--generate", "4097"],
            ["bad", "https://example.org/model?key=value"],
        ):
            with self.subTest(args=args):
                self.invoke("profile", "save", *args, fail=True)
        self.assertEqual(profiles.names(), [])
        self.invoke("profile", "save", "lab", "s5-nano")
        self.assertIn(
            "--replace",
            self.invoke("profile", "save", "lab", "qwen4", fail=True),
        )
        with patch.object(managed, "run", side_effect=AssertionError):
            for bad in [
                {"model": "s5-nano", "key": "private-value"},
                {"model": "--no-auth"},
                {"model": "s5-nano", "slots": True},
                {"model": "s5-nano", "remote": "foo"},
            ]:
                profiles.path_for("lab").write_text(json.dumps(bad))
                self.assertNotIn(
                    "private-value", self.invoke("run", "@lab", fail=True)
                )
