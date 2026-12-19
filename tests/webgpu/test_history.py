"""Run metadata, recovery lifecycle and privacy guarantees."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from ygaraty.backends.webgpu import cli, daemon, history


class RunHistoryTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(
            patch.dict(
                os.environ,
                XDG_STATE_HOME=root,
                YGARATY_NO_HISTORY="",
                YGARATY_SESSIONS_FILE=root + "/sessions.json",
            )
        )
        self.args = SimpleNamespace(
            command="run",
            model="qwen3.5-0.8b",
            remote=["studio", "worker"],
            planned_quant="Q4_K_M",
            planned_backends=["metal", "vulkan"],
            planned_tokens=128,
            planned_context=2048,
            slots=1,
            workspace="/private/path",
            key="private-key",
            messages=["private-prompt"],
            public_url="https://private-server",
        )

    def invoke(self, *args, fail=False):
        with (
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()),
        ):
            if fail:
                with self.assertRaises(SystemExit):
                    cli.main(["history", *args])
            else:
                self.assertEqual(cli.main(["history", *args]), 0)
        return out.getvalue()

    def test_metrics_and_privacy(self):
        run = history.begin(self.args, os.getpid())
        monitor = history.Monitor(run_id=run)
        monitor.update(
            dict(
                state="ready",
                stats={
                    "total_tokens": 18,
                    "ttft_s": {"average": 0.1},
                    "tokens_per_s": {"average": 21.5},
                    "prompt": "private-text",
                },
                workers=[
                    {
                        "gpuPeakBytes": 1024,
                        "backend": "Metal",
                        "allocated_bytes": 42,
                    },
                    {
                        "backend": "Vulkan",
                        "gpu_peak_bytes": 51,
                        "allocated_bytes": 200,
                    },
                ],
            )
        )
        monitor.update(
            dict(
                state="ready",
                workers=[{"gpuPeakBytes": 16}],
                stats={
                    "total_tokens": 21,
                    "ttft_s": {"average": "private-data"},
                },
            )
        )
        history.finish(run, "stopped")
        history.finish(run, "failed")
        monitor.update(dict(state="ready", stats={"total_tokens": 100}))
        report = json.loads(self.invoke("show", run, "--json"))
        self.assertEqual(report["state"], "stopped")
        self.assertEqual(report["settings"]["quant"], "Q4_K_M")
        self.assertEqual(report["settings"]["context"], 2048)
        self.assertEqual(
            report["metrics"],
            dict(
                tokens=21,
                peak_gpu_bytes=1024,
                allocated_bytes=242,
                backends=["metal", "vulkan"],
                ttft_s=0.1,
                tokens_per_s=21.5,
            ),
        )
        self.assertGreaterEqual(report["duration_s"], 0)
        self.assertNotIn(b"private", history.path().read_bytes())
        self.assertEqual(history.path().stat().st_mode & 0o777, 0o600)
        self.assertIn(
            run, self.invoke("--remote", "worker", "--model", "QWEN3.5-0.8B")
        )
        self.assertNotIn(run, self.invoke("--remote", "work"))

    def test_reuse_name_and_clear_keeps_live(self):
        for reason in ("restarted", "switched", None):
            rid = history.begin(self.args, os.getpid())
            daemon.register_session(
                dict(id="coding", history_id=rid, pid=os.getpid())
            )
            if reason:
                daemon.unregister_session("coding", reason)
        self.assertEqual(len(json.loads(self.invoke("--json"))), 3)
        self.invoke("clear", "--remote", "worker", "--yes", fail=True)
        with patch("sys.stdin.isatty", return_value=False):
            self.invoke("clear")
        self.assertIn("Cleared 2", self.invoke("clear", "--yes"))
        self.assertIn(rid, self.invoke())
        self.assertIn("coding", daemon.load_sessions())

    def test_rerun_uses_only_validated_settings(self):
        run = history.begin(self.args, os.getpid())
        _, commands = cli.build_parser()
        args = commands.choices["history"].parse_args(
            ["rerun", run, "--terminal-chat"]
        )
        with patch.object(cli, "main", return_value=0) as start:
            history.run(args, commands.choices["run"])
            argv = start.call_args.args[0]
            self.assertEqual(
                [x for x in argv if x.startswith("--remote=")],
                ["--remote=studio", "--remote=worker"],
            )
            self.assertIn("--terminal-chat", argv)
            self.assertIn("--generate=128", argv)
            self.assertNotIn("private", str(argv))
            with history.database() as db:
                db.execute(
                    "UPDATE runs SET settings=?",
                    (json.dumps({"model": "s5-nano", "public": True}),),
                )
            with self.assertRaises(ValueError):
                history.run(args, commands.choices["run"])
            start.assert_called_once()

    def test_custom_source_failure_and_opt_out(self):
        self.args.model = "https://host/path?key=private"
        with self.assertRaises(ValueError), history.foreground(self.args):
            raise ValueError("private-message")
        (row,) = json.loads(self.invoke("--json"))
        self.assertEqual(row["state"], "failed")
        self.assertFalse(row["rerunnable"])
        self.assertNotIn("private", str(row))
        self.invoke("rerun", row["id"], fail=True)
        with patch.dict(os.environ, YGARATY_NO_HISTORY="1"):
            self.assertIsNone(history.begin(self.args, os.getpid()))
        self.assertEqual(len(json.loads(self.invoke("--json"))), 1)

    def test_dry_run_and_background_child_do_not_write(self):
        with redirect_stdout(io.StringIO()):
            cli.main(["run", "s5-nano", "--dry-run"])
        with (
            patch.dict(os.environ, YGARATY_BACKGROUND_STATE="child"),
            history.foreground(self.args),
        ):
            pass
        self.assertEqual(self.invoke("--json").strip(), "[]")
        self.assertFalse(history.path().exists())
