"""CLI monitoring, remote management and completion with isolated state."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from ygaraty import update
from ygaraty.backends.webgpu import (
    cli,
    completion,
    daemon,
    remote_peer,
    remotes,
)


class CliPolishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(
            os.environ,
            XDG_CONFIG_HOME=tmp.name,
            YGARATY_SESSIONS_FILE=str(self.root / "sessions.json"),
        )
        env.start()
        self.addCleanup(env.stop)
        remotes.profile_path().parent.mkdir()
        remotes.profile_path().write_text(
            json.dumps(
                {name: {"destination": name} for name in ("studio", "linux")}
            )
        )
        self.log = self.root / "test.log"
        self.row = dict(
            id="model-8765",
            model="model",
            pid=os.getpid(),
            port=8765,
            state="ready",
            remote="studio",
            log_file=str(self.log),
            chat_url="http://localhost:8765/chat#key=private",
            restart={"argv": ["private"]},
        )
        self.report = dict(
            version="ygaraty test",
            python="3.13",
            backend="metal",
            gpu_gib=24,
            available_gib=11.2,
            free_bytes=500 << 30,
            native=True,
            cached=[],
            commands=["run", "join"],
        )

    def invoke(self, *args, code=0):
        with (
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
        ):
            try:
                result = cli.main(list(args))
            except SystemExit as exc:
                result = exc.code
        self.assertEqual(result, code, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_watch_json_keeps_failures_and_omits_secrets(self):
        daemon.register_session(self.row)

        def advance(_):
            if daemon.load_sessions(prune=False):
                daemon.record_failure(self.row)
                daemon.unregister_session(self.row["id"])
            else:
                raise KeyboardInterrupt

        with patch.object(daemon.time, "sleep", side_effect=advance):
            out, _ = self.invoke("ps", "--watch", "--json")
        self.assertEqual(
            [json.loads(line)[0]["state"] for line in out.splitlines()],
            ["ready", "failed"],
        )
        self.assertNotIn("private", out)
        self.assertNotIn("\033", out)
        out, _ = self.invoke("status", "8765", code=1)
        self.assertIn("ygaraty logs model-8765", out)
        _, err = self.invoke("open", "8765", code=1)
        self.assertIn("logs model-8765", err)

    def test_watch_releases_terminal(self):
        with (
            patch.dict(os.environ, TERM="xterm"),
            patch.object(daemon.time, "sleep", side_effect=KeyboardInterrupt),
            patch("sys.stdout.isatty", return_value=True),
            patch("sys.stdout.write") as write,
        ):
            self.assertEqual(cli.main(["ps", "-w"]), 0)
            output = "".join(call.args[0] for call in write.call_args_list)
        self.assertIn("\033[?1049h", output)
        self.assertIn("\033[?25h\033[?1049l", output)

    def test_follow_masks_fragment_across_writes_and_drains_last_line(self):
        self.log.write_text("before\n/chat#key=pri")

        def exiting(pid):
            with self.log.open("a") as log:
                log.write("vate\nlast")
            return False

        with (
            patch.object(
                daemon,
                "load_sessions",
                return_value={self.row["id"]: self.row},
            ),
            patch.object(daemon, "_is_alive", side_effect=exiting),
        ):
            out, _ = self.invoke("logs", "8765", "--follow", "-n", "1")
            self.assertEqual(out, "/chat#key=[redacted]\nlast")
            self.assertEqual(self.invoke("logs", "8765", "-n", "0")[0], "")

    def test_inkling_worker_runtime_and_diagnostics(self):
        self.report.update(native=True, deno="deno 2")
        with (
            patch.object(remotes, "probe", return_value=self.report),
            patch.object(remotes.socket, "socket"),
            patch.object(daemon, "start_background", return_value=0) as start,
            patch("ygaraty.backends.webgpu.preview.plan", return_value={"notes": []}),
        ):
            for command in [("doctor", "--remote"), ("remote", "check")]:
                self.assertIn("deno 2", self.invoke(*command, "studio")[0])
            for mode in ("remote", "local"):
                self.invoke("run", "inkling-2-mini", "--remote", "studio", "--coordinator", mode)
                self.assertEqual(start.call_args.kwargs["remote_job"]["runtime"], "native")
        self.assertEqual(remotes.check_worker(self.report, "ggml-org/Inkling-2-Mini-GGUF"), "native")
        no_native = dict(self.report, native=False)
        with self.assertRaisesRegex(ValueError, "native toolchain"):
            remotes.check_worker(no_native, "ggml-org/Inkling-2-Mini-GGUF")
        with self.assertRaisesRegex(ValueError, "native toolchain"):
            remotes.check_worker(no_native, "qwen3.5-0.8b")

    def test_local_coordinator_sends_selected_runtime_to_ssh(self):
        with (
            patch.object(remotes, "probe", return_value=dict(self.report, deno="deno 2")),
            patch.object(remotes.socket, "socket"),
            patch.object(daemon, "start_background", return_value=0) as start,
            patch("ygaraty.backends.webgpu.preview.plan", return_value={"notes": []}),
            patch.object(remotes.signal, "signal"),
            patch.object(remotes, "start_coordinator"),
            patch.object(remotes, "stop_coordinator"),
            patch.object(remotes, "wait_for_invite", return_value=urlsplit("http://localhost/join")),
            patch.object(remotes.subprocess, "Popen") as ssh,
        ):
            link = ssh.return_value
            link.poll.return_value = link.returncode = 1
            for model, runtime in [("inkling-2-mini", "native"), ("s5-nano", "native")]:
                self.invoke("run", model, "--remote", "studio", "--coordinator", "local")
                args = start.call_args.args[1]
                with self.assertRaisesRegex(ValueError, "Remote process exited"):
                    remotes.supervise(args, start.call_args.kwargs["remote_job"])
                payload = json.loads(link.stdin.write.call_args.args[0])
                self.assertEqual(payload["args"], ["join", "--runtime", runtime])

    def test_remote_diagnostics(self):
        with patch.object(remotes, "probe", return_value=self.report):
            out, _ = self.invoke("doctor", "--remote", "studio")
            self.assertIn("metal · ready", out)
            self.report["missing"] = {"run": ["--warmup"]}
            out, _ = self.invoke(
                "doctor", "--remote", "studio", "--json", code=1
            )
            self.assertIn(
                "remote update studio --dry-run", json.loads(out)["issues"][0]
            )

    def test_remote_update_transmits_data_on_stdin_then_verifies(self):
        with (
            patch.object(remotes.subprocess, "run") as run,
            patch.object(remotes, "probe", return_value=self.report) as probe,
        ):
            run.return_value.returncode = 0
            self.invoke("remote", "update", "studio", "--ref", "stable/test")
            self.assertNotIn("stable/test", str(run.call_args.args))
            self.assertEqual(
                json.loads(run.call_args.kwargs["input"]),
                dict(update=True, ref="stable/test", dry_run=False),
            )
            probe.assert_called_once()
            run.reset_mock()
            self.invoke(
                "remote", "update", "studio", "--ref", "a;echo", code=1
            )
            daemon.register_session(self.row)
            _, err = self.invoke("remote", "update", "studio", code=1)
            self.assertIn("stop model-8765", err)
            run.assert_not_called()

    def test_peer_dry_run_and_active_guard(self):
        job = dict(ref="main", dry_run=True)
        with (
            patch.object(update, "installation_root", return_value=self.root),
            patch.object(update, "main", return_value=0) as main,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(remote_peer.update_runtime(job), 0)
            main.assert_not_called()
            job["dry_run"] = False
            self.assertEqual(remote_peer.update_runtime(job), 0)
            main.assert_called_once_with(["--ref", "main"])
            daemon.register_session(self.row)
            self.assertEqual(remote_peer.update_runtime(job), 1)
            main.assert_called_once()

    def test_completion(self):
        daemon.register_session(self.row)
        suggest = completion.candidates
        self.assertEqual(suggest(["87", "restart"]), ["8765"])
        self.assertEqual(suggest(["st", "remote", "update"]), ["studio"])
        self.assertEqual(
            suggest(["--remote=s", "doctor"]), ["--remote=studio"]
        )
        self.assertEqual(
            suggest(["", "run", "--remote", "studio", "--remote"]), ["linux"]
        )
        groups = [("hf", self.root, "sample/model", self.root, [])]
        with patch.object(
            completion.models_cache, "cached_groups", return_value=groups
        ):
            self.assertIn("sample/model", suggest(["sample", "run"]))
            self.assertIn("sample/model", suggest(["sample", "rm"]))

    def test_reconnecting_status_skips_unavailable_tunnel(self):
        daemon.register_session(
            dict(
                self.row,
                state="reconnecting",
                api_url="http://localhost:8765/v1",
            )
        )
        out, _ = self.invoke("status", "8765", code=3)
        self.assertIn("ps --watch", out)
