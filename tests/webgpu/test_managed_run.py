"""Session lifecycle checks with isolated state, fake processes and no weights."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ygaraty.backends import progress
from ygaraty.backends.webgpu import cli, daemon, managed, remotes


class ManagedRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "YGARATY_SESSIONS_FILE": str(self.root / "sessions.json"),
                    "YGARATY_WORKSPACE_ROOT": str(self.root / "runs"),
                },
            )
        )
        self.enterContext(
            patch.object(daemon, "_identity", return_value="verified")
        )
        self.enterContext(patch.object(daemon, "_is_alive", return_value=True))
        # Leave asyncio's socket pair intact when terminal chat starts its loop.
        self.sockets = self.enterContext(patch.object(managed, "socket"))
        self.enterContext(
            patch.object(
                managed.diagnostics, "_available_ram_gib", return_value=8
            )
        )
        self.enterContext(
            patch(
                "ygaraty.backends.webgpu.preview.plan",
                return_value={
                    "notes": [],
                    "estimated_ram_bytes": 1 << 30,
                    "quant": "Q4_K_M",
                },
            )
        )
        self.start = self.enterContext(
            patch.object(daemon, "start_background", side_effect=self.spawn)
        )
        self.stop = self.enterContext(patch.object(daemon, "_stop_entry"))
        self.old = dict(
            id="coding",
            name="coding",
            model="s5-nano",
            pid=4312,
            port=8765,
            state="ready",
            workspace=str(self.root / "old"),
            identity="verified",
            restart={"argv": ["run", "s5-nano", "--name", "coding"]},
        )
        daemon.register_session(self.old)

    def spawn(self, argv, args, **kwargs):
        args.started_entry = daemon.register_session(
            dict(
                id=args.name or "replacement",
                pid=2345,
                state="ready",
                model=args.model,
                port=args.port,
                workspace=str(args.workspace),
                identity="verified",
            )
        )
        return 0

    def invoke(self, *argv, fail=False):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(out):
            if fail:
                with self.assertRaises(SystemExit) as exc:
                    cli.main(list(argv))
                self.assertNotEqual(exc.exception.code, 0)
            else:
                self.assertEqual(cli.main(list(argv)), 0)
            return out.getvalue()

    def test_typo_fails_before_remote_or_session_lookup(self):
        with patch.object(remotes, "lookup") as lookup, patch.object(daemon, "load_sessions") as sessions:
            text = self.invoke("run", "qwne3.5-0.8B", "--remote", "studio", fail=True)
        self.assertIn("Did you mean 'qwen3.5-0.8b'", text)
        self.assertNotIn("Coordinator", text)
        lookup.assert_not_called()
        sessions.assert_not_called()
        self.start.assert_not_called()

    def test_remote_vision_checks_before_switch_and_schedules_chat_sync(self):
        report = dict(cached=[], native=True, backend="metal", gpu_gib=24,
                      version="test", python="3", free_bytes=10 << 30,
                      vision=False, chat_hash="older", mode_flags=[])
        flags = ["qwen3.5-0.8b", "--remote", "studio", "--mode", "vision"]
        with (patch.object(remotes, "lookup", return_value={}),
              patch.object(remotes, "probe", return_value=report)):
            text = self.invoke("switch", "coding", *flags, fail=True)
            self.assertIn("Vision unavailable", text)
            self.stop.assert_not_called()
            self.start.assert_not_called()
            report.update(vision=True, mode_flags=["--mode"])
            self.invoke("run", *flags, "--bg")
            job = self.start.call_args.kwargs["remote_job"]
            self.assertTrue(job["sync_chat"])
            self.assertEqual(remotes.modality_options(self.start.call_args.args[1], job["mode_flags"]),
                             ["--mode", "vision"])

    def test_named_qwen4_wait_shows_connection_and_transfer(self):
        terminal = io.StringIO()
        terminal.isatty = lambda: True
        daemon.unregister_session("coding")
        report = dict(offline_cache="P7", cached=[], native=True, backend="metal",
                      gpu_gib=24, ram_gib=24, version="test", python="3", free_bytes=100 << 30)
        updates = [
            dict(state="preparing", stages=[dict(name="m5", state=remotes.download_label(frame))])
            for frame in (b"@metadata", b"@retry", b"@download 1000000000 4000000000 5.00")
        ]
        with (
            patch.object(remotes, "lookup", return_value={}),
            patch.object(remotes, "probe", return_value=report),
            patch("importlib.util.find_spec", return_value=True),
            patch.object(daemon, "current_session", side_effect=[*updates, dict(state="ready")]),
            patch.object(managed.time, "sleep"),
            patch("sys.stdin.isatty", return_value=True),
            patch("sys.stdin.readline", return_value="yes"),
            redirect_stderr(terminal),
            redirect_stdout(terminal),
            patch.object(progress, "interactive", return_value=False),
        ):
            self.assertEqual(cli.main(["run", "qwen4", "--remote", "m5", "--name", "coding", "--wait"]), 0)
        text = terminal.getvalue()
        job = self.start.call_args.kwargs["remote_job"]
        self.assertTrue(job["internal_cache"])
        self.assertEqual(job["quant"], "IQ2_S")
        self.assertIn("m5 checking Hugging Face", text)
        self.assertIn("trying another address", text)
        self.assertIn("m5 download 25%", text)

    def test_disconnected_volume(self):
        from ygaraty.backends.webgpu.remote_peer import offline_cache

        folder = self.root / "hf"
        with patch.dict(os.environ, {"YGARATY_HF_CACHE_DIR": str(folder)}):
            self.assertIsNone(offline_cache())
            folder.symlink_to(self.root / "missing")
            self.assertTrue(offline_cache())
            (self.root / "missing").mkdir()
            self.assertIsNone(offline_cache())
            self.assertTrue(folder.is_symlink())

    def test_offline_worker_requires_consent_before_launch_or_stop(self):
        report = dict(offline_cache="P7", cached=[], native=True, backend="metal",
                      gpu_gib=24, version="test", python="3", free_bytes=10 << 30)
        flags = ["qwen3.5-0.8B", "--remote", "studio", "--bg"]
        with patch.object(remotes, "lookup", return_value={}), patch.object(remotes, "probe", return_value=report):
            text = self.invoke("run", *flags, fail=True)
            self.assertIn("P7 is offline", text)
            self.assertIn("--download-to-internal", text)
            self.invoke("switch", "coding", *flags, fail=True)
            self.stop.assert_not_called()
            self.start.assert_not_called()
            self.invoke("run", *flags, "--download-to-internal")
            self.assertTrue(self.start.call_args.kwargs["remote_job"]["internal_cache"])
            self.assertEqual(self.start.call_args.args[1].model, "qwen3.5-0.8b")

    def test_prompt_defaults_to_no_and_remembers_approval_for_preflight(self):
        args = SimpleNamespace(model="qwen3.5-0.8b")
        report = dict(offline_cache="P7", cached=[])
        with patch("sys.stdin.isatty", return_value=True), patch("sys.stderr.isatty", return_value=True), \
                patch("sys.stdin.readline", side_effect=["", "n", "yes"]) as read, redirect_stdout(io.StringIO()):
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "Reconnect"):
                    remotes.use_internal_cache(args, report, "studio", None)
            for _ in range(2):
                self.assertTrue(remotes.use_internal_cache(args, report, "studio", None))
            self.assertEqual(read.call_count, 3)
            self.assertFalse(remotes.use_internal_cache(args, {}, "studio", None))

    def test_isolation_and_explicit_conflicts(self):
        for flags in (
            ["--name", "coding"],
            ["--name", "123"],
            ["--port=8765"],
            ["--workspace", self.old["workspace"]],
        ):
            self.invoke("run", "s5-nano", "--bg", *flags, fail=True)
        self.start.assert_not_called()
        self.invoke("run", "s5-nano", "--name", "research", "--wait")
        row = daemon.load_sessions()["research"]
        self.assertEqual(row["port"], 8766)
        self.assertNotEqual(row["workspace"], self.old["workspace"])
        self.assertIn("research", row["workspace"])

    def test_port_in_use_by_external_listener(self):
        import errno

        bind = self.sockets.socket.return_value.__enter__.return_value.bind
        bind.side_effect = [OSError(errno.EADDRINUSE, "busy"), None]
        self.assertEqual(managed.choose_port("localhost", 8765, {}, False), 8766)
        self.assertEqual(bind.call_count, 2)

    def test_capacity_checked_before_start(self):
        with patch.object(
            managed.diagnostics, "_available_ram_gib", return_value=0.25
        ):
            text = self.invoke("run", "s5-nano", "--bg", fail=True)
        self.assertIn("coding", text)
        self.assertIn("GiB available", text)
        self.start.assert_not_called()

    def test_switch_validates_and_reuses_name_and_port(self):
        with patch(
            "ygaraty.backends.webgpu.preview.plan",
            side_effect=ValueError("missing"),
        ):
            self.invoke("switch", "coding", "missing", fail=True)
        self.stop.assert_not_called()
        self.invoke("switch", "coding", "qwen3.5-0.8b", "--generate", "64")
        self.stop.assert_called_once_with(self.old)
        self.assertEqual(daemon.load_sessions()["coding"]["port"], 8765)
        argv = self.start.call_args.args[0]
        self.assertEqual(argv[0], "run")
        self.assertIn("--name", argv)
        self.assertNotIn("coding-previous", daemon.failed_sessions())

    def test_switch_remote_validation_precedes_stop(self):
        with (
            patch.object(remotes, "lookup", return_value={}),
            patch.object(
                remotes, "probe", side_effect=ValueError("worker offline")
            ),
        ):
            result = self.invoke(
                "switch", "coding", "s5-nano", "--remote", "studio", fail=True
            )
        self.assertIn("worker offline", result)
        self.stop.assert_not_called()

    def test_failed_switch_offers_previous_recipe(self):
        self.start.side_effect = ValueError("load failed")
        result = self.invoke("switch", "qwen3.5-0.8b", fail=True)
        self.assertIn("ygaraty restart coding-previous", result)
        self.assertEqual(
            daemon.failed_sessions()["coding-previous"]["restart"],
            self.old["restart"],
        )

    def test_interactive_remote_follows_startup_unless_detached(self):
        def start(argv, args, explicit, switching, target):
            args.started_entry = self.old
            return 0

        with (
            patch.object(managed, "prepare", side_effect=start),
            patch.object(managed, "wait_ready") as wait,
            patch.object(progress, "interactive", return_value=True),
        ):
            self.invoke("run", "s5-nano", "--remote", "studio")
            wait.assert_called_once()
            wait.reset_mock()
            self.invoke("run", "s5-nano", "--remote", "studio", "--bg")
            wait.assert_not_called()

    def test_terminal_chat_waits_and_keeps_prompt_out_of_supervisor(self):
        from ygaraty.backends.webgpu import terminal_chat

        target = terminal_chat.Target(
            "http://127.0.0.1:8765", "private-key", object(),
            model="s5-nano", context=4096,
        )
        events = []

        def start(argv, args, explicit, switching, name):
            self.assertNotIn("--terminal-chat", argv)
            args.started_entry = self.old
            return 0

        def attach(entry):
            self.assertEqual(events, ["ready"])
            self.assertIs(entry, self.old)
            return target

        with (
            patch.object(managed, "prepare", side_effect=start),
            patch.object(managed, "wait_ready", side_effect=lambda *a: events.append("ready")),
            patch.object(terminal_chat.Target, "from_entry", side_effect=attach),
            patch.object(terminal_chat, "terminal_chat", return_value="quit") as chat,
            patch.object(progress, "interactive", return_value=False),
        ):
            output = self.invoke("run", "s5-nano", "--remote", "studio",
                                 "--terminal-chat", "--no-status-bar")
        self.assertNotIn("private-key", output)
        self.assertEqual(chat.call_args.args, (target.base, target.key))
        self.assertIs(chat.call_args.kwargs["opener"], target.opener)
        self.assertFalse(chat.call_args.kwargs["status_bar"])
        self.assertEqual(chat.call_args.kwargs["context"], 4096)
        self.stop.assert_called_once_with(self.old)
        self.assertNotIn("coding", daemon.load_sessions())

    def test_terminal_detach_or_replacement_keeps_session(self):
        from ygaraty.backends.webgpu import terminal_chat

        target = terminal_chat.Target("http://localhost", "key", object())
        with (
            patch.object(terminal_chat.Target, "from_entry", return_value=target),
            patch.object(terminal_chat, "terminal_chat", return_value=None) as chat,
            redirect_stdout(io.StringIO()),
        ):
            managed.chat_with_worker(self.old, False)
            self.assertIn("coding", daemon.load_sessions())
            daemon.register_session(dict(self.old, pid=9999))
            chat.return_value = "quit"
            managed.chat_with_worker(self.old, False)
        self.stop.assert_not_called()
        self.assertEqual(daemon.load_sessions()["coding"]["pid"], 9999)

    def test_terminal_timeout_and_conflicts(self):
        flags = ["run", "s5-nano", "--remote", "first", "--remote", "second", "--terminal-chat"]
        with patch.object(managed, "prepare") as prepare, patch.object(managed, "chat_with_worker") as chat:
            for flag in ("--bg", "--open-chat", "--no-terminal-chat", "--prepare-only"):
                self.assertIn("--terminal-chat", self.invoke(*flags, flag, fail=True))
            prepare.assert_not_called()
            def start(argv, args, *rest):
                args.started_entry = self.old
                return 0
            prepare.side_effect = start
            with patch.object(managed, "wait_ready", side_effect=TimeoutError("timeout")):
                self.assertIn("timeout", self.invoke(*flags, fail=True))
            chat.assert_not_called()
            with patch.object(managed, "wait_ready"):
                chat.return_value = 0
                self.invoke(*flags, "--wait")
            chat.assert_called_once_with(self.old, False)

    def test_wait_shows_worker_download(self):
        loading = dict(
            self.old,
            state="preparing",
            stages=[
                dict(
                    name="studio",
                    state="download 25% · 0.50/2.00 GB · 25.0 MB/s",
                )
            ],
        )
        with (
            patch.object(
                daemon, "current_session", side_effect=[loading, self.old]
            ),
            patch.object(managed.time, "sleep"),
            redirect_stderr(io.StringIO()) as err,
            redirect_stdout(io.StringIO()),
        ):
            managed.wait_ready(self.old, 10, managed.time.monotonic())
        self.assertIn("studio download 25%", err.getvalue())
        self.assertIn("25.0 MB/s", err.getvalue())

    def test_wait_release_and_warmup(self):
        with (
            patch.object(managed, "free_memory", side_effect=[2, 4]),
            patch.object(managed.time, "sleep") as sleep,
        ):
            managed.wait_release({"studio": 2}, 10)
            sleep.assert_called_once()
        with (
            patch.object(
                daemon,
                "current_session",
                side_effect=[
                    dict(self.old, warmed=False),
                    dict(self.old, warmed=True),
                ],
            ),
            patch.object(managed.time, "sleep") as sleep,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            managed.wait_ready(self.old, 10, managed.time.monotonic())
            sleep.assert_called_once()

    def test_timeout_and_failure_are_nonzero(self):
        self.start.side_effect = (
            lambda argv, args: setattr(
                args, "started_entry", dict(self.old, state="loading")
            )
            or 0
        )
        with patch.object(managed.time, "monotonic", side_effect=[0, 0, 2]):
            result = self.invoke(
                "run", "s5-nano", "--wait", "--timeout", "1", fail=True
            )
        self.assertIn("remains in the background", result)
        self.stop.assert_not_called()
        with (
            patch.object(daemon, "_is_alive", return_value=False),
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaisesRegex(ValueError, "logs coding"):
                managed.wait_ready(self.old, 5, 0)

    def test_interactive_selector_and_plain_output(self):
        other = dict(
            self.old, id="second", model="qwen4", remote="studio", port=8767
        )
        with (
            patch("sys.stdin", io.StringIO("2\n")) as inp,
            redirect_stderr(io.StringIO()) as err,
            redirect_stdout(io.StringIO()) as out,
        ):
            for stream in (inp, err, out):
                stream.isatty = lambda: True
            choice = daemon._resolve_target(
                {"coding": self.old, "second": other}, None
            )
        self.assertEqual(choice, other)
        for label in ("qwen4", "studio", "8767", "ready"):
            self.assertIn(label, err.getvalue())
        with (
            redirect_stderr(io.StringIO()) as out,
            progress.run_progress("demo"),
        ):
            progress.stage("Worker", "joining", download=True)
        self.assertNotIn("\033", out.getvalue())
        self.assertIn("joining", out.getvalue())

    def test_changed_context_uses_separate_workspace(self):
        args = SimpleNamespace(
            model="s5-nano",
            contributors=1,
            bundle=None,
            bundle_url=None,
            name="chat",
            workspace=None,
            port=8765,
            context=2048,
            generate=64,
        )
        path = managed.local_workspace(args, {})
        path.mkdir(parents=True)
        (path / "bootstrap.json").write_text(
            json.dumps({"recipe": {"context": 4096, "generate": 64}})
        )
        self.assertNotEqual(managed.local_workspace(args, {}), path)
        args.workspace = path
        with self.assertRaisesRegex(ValueError, "different generation"):
            managed.local_workspace(args, {})
