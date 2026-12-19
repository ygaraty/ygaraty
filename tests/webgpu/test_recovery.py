"""Managed session recovery without SSH, a local HTTP server or GPU."""

import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ygaraty.backends.native.qwen4_session import Session
from ygaraty.backends.webgpu import cli, daemon, recovery, remote_peer, remotes


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(
            os.environ, YGARATY_SESSIONS_FILE=str(self.root / "sessions.json")
        )
        env.start()
        self.addCleanup(env.stop)
        self.argv = ["run", "demo", "--port", "8787", "--bg"]
        self.row = dict(
            id="demo-8787",
            port=8787,
            pid=991231,
            identity="original",
            started_at=0,
            log_file=str(self.root / "log"),
            workspace=str(self.root),
            restart=recovery.recipe(self.argv, None),
        )

    def test_failed_logs_and_relaunch(self):
        Path(self.row["log_file"]).write_text("error: #key=private\n")
        daemon.save_sessions({self.row["id"]: self.row})
        with (
            patch.object(daemon, "_is_alive", return_value=False),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(cli.main(["ps", "--failed", "--json"]), 0)
            (failed,) = json.loads(out.getvalue())
            self.assertEqual(failed["state"], "failed")
            self.assertNotIn("restart", failed)
            self.assertEqual(cli.main(["logs", "8787"]), 0)
            self.assertNotIn("private", out.getvalue())
        with (
            patch.object(daemon, "_stop_entry") as stop,
            patch.object(
                recovery.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=0),
            ) as run,
        ):
            self.assertEqual(cli.main(["restart", "8787"]), 0)
            stop.assert_not_called()
            self.assertEqual(run.call_args.args[0][3:], self.argv)
        daemon.register_session(self.row)
        self.assertEqual(daemon.failed_sessions(), {})

    def test_restart_all_skips_unverifiable_sessions(self):
        live = {
            "demo-8787": self.row,
            "older": dict(self.row, id="older", restart=None),
        }
        with (
            patch.object(daemon, "load_sessions", return_value=live),
            patch.object(daemon, "_stop_entry") as stop,
            patch.object(daemon, "unregister_session"),
            patch.object(
                recovery.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=0),
            ) as run,
        ):
            self.assertEqual(cli.main(["restart", "--all"]), 1)
            stop.assert_called_once_with(self.row)
            run.assert_called_once()

    def test_profile_change_before_restart_keeps_session_alive(self):
        self.row.update(
            remote="studio",
            restart=recovery.recipe(
                self.argv, {"profile": {"destination": "old"}}
            ),
        )
        with (
            patch.object(
                remotes, "lookup", return_value={"destination": "new"}
            ),
            patch.object(daemon, "_stop_entry") as stop,
        ):
            with self.assertRaisesRegex(ValueError, "profile changed"):
                recovery.restart(self.row, True)
            stop.assert_not_called()

    def test_inkling_restart_checks_native_before_stopping(self):
        profile = dict(destination="studio")
        argv = ["run", "inkling-2-mini", "--remote", "studio"]
        self.row.update(model="inkling-2-mini", coordinator="remote", remote="studio",
                        restart=recovery.recipe(argv, dict(profile=profile)))
        with (
            patch.object(remotes, "lookup", return_value=profile),
            patch.object(remotes, "probe", return_value=dict(native=False, deno="deno 2")) as probe,
            patch.object(daemon, "_stop_entry") as stop,
            patch.object(daemon, "unregister_session"),
            patch.object(recovery.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
        ):
            with self.assertRaisesRegex(ValueError, "native toolchain"):
                recovery.restart(self.row, True)
            stop.assert_not_called()
            probe.return_value = dict(native=True)
            recovery.restart(self.row, True)
            stop.assert_called_once()

    def test_split_restart_captures_ranges_before_unregister(self):
        profiles = [dict(destination=name) for name in ("first", "second")]
        state = self.root / "startup.json"
        ranges = [[0, 17], [17, 48]]
        state.write_text(json.dumps(dict(stages=[dict(layers=x) for x in ranges])))
        self.row.update(remote="first,second", state_file=str(state),
                        restart=recovery.recipe(self.argv, dict(profiles=profiles)))
        with (
            patch.object(remotes, "lookup", side_effect=profiles),
            patch.object(remotes, "probe", return_value=dict(native=True)),
            patch.object(daemon, "_stop_entry"),
            patch.object(daemon, "unregister_session", side_effect=lambda _, reason: state.unlink()) as unregister,
            patch.object(recovery.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run,
        ):
            recovery.restart(self.row, True)
        env = run.call_args.kwargs["env"]
        unregister.assert_called_once_with(self.row["id"], "restarted")
        self.assertEqual(json.loads(env["YGARATY_SPLIT_RANGES"]), ranges)
        self.assertEqual(env["YGARATY_SPLIT_RESTART"], str(self.root))

    def test_reconnect_request_is_consumed_once(self):
        state = self.root / "startup.json"
        self.row.update(remote="studio", state_file=str(state))
        with (
            patch.object(
                daemon,
                "load_sessions",
                return_value={self.row["id"]: self.row},
            ),
            patch.dict(os.environ, YGARATY_BACKGROUND_STATE=str(state)),
        ):
            self.assertEqual(cli.main(["reconnect", "8787"]), 0)
            self.assertTrue(recovery.requested())
            self.assertFalse(recovery.requested())

    def test_private_launch_options_are_not_saved(self):
        for arg in (
            "https://example.org/path?signature=secret",
            "--api-key=abc",
            "--turn-secret",
        ):
            self.assertIsNone(recovery.recipe(self.argv + [arg], None))

    def test_worker_diagnostics_exclude_credentials(self):
        lines = [
            "error: Bearer abc",
            "error: https://example.org/",
            "error: owner.key=abc",
            "ygaraty-qwen4-worker: native stage forward failed",
            "Qwen4 warmup error: expired",
        ]
        self.assertEqual(
            list(remote_peer.diagnostics_tail("\n".join(lines))), lines[-2:]
        )

    def test_remote_runtime_and_lower_memory_selection(self):
        with self.assertRaisesRegex(ValueError, "Update"):
            remotes.check_runtime(dict(commands=["launch"]), "run")
        args = SimpleNamespace(
            model="qwen4-35b-a3b",
            coordinator="remote",
            remote_model=None,
            quant=None,
            backend="auto",
        )
        report = dict(
            backend="metal", ram_gib=24, compact_qwen4=["model", "table"]
        )
        self.assertEqual(
            remotes.compact_model(args, report), ["model", "table"]
        )
        args.quant = "Q4_K_M"
        self.assertIsNone(remotes.compact_model(args, report))
        args.quant = None
        report["compact_qwen4"] = None
        with self.assertRaisesRegex(ValueError, "IQ2_S"):
            remotes.compact_model(args, report)

    def test_warmup_failure_never_marks_ready(self):
        slot = SimpleNamespace(ready=True, failed=False, polling=True)
        session = SimpleNamespace(
            warmup_enabled=True,
            join_lock=threading.Lock(),
            _warmup_started=False,
            warmed=False,
            slots=[slot],
            generate=Mock(side_effect=RuntimeError("GPU failed")),
        )
        with patch("threading.Thread") as thread:
            Session.maybe_start_warmup(session)
            thread.call_args.kwargs["target"]()
        self.assertTrue(session.warmup_failed)
        self.assertFalse(session.warmed)

    def test_only_ssh_losses_trigger_automatic_recovery(self):
        for status in (255, -9, -15):
            self.assertTrue(remotes.transport_lost(status))
        for status in (0, 1, 2):
            self.assertFalse(remotes.transport_lost(status))

    def test_runtime_checks_required_flags(self):
        with self.assertRaisesRegex(ValueError, "warmup"):
            remotes.check_runtime(
                {"commands": ["run"], "missing": {"run": ["--warmup"]}}, "run"
            )
