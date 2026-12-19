"""Offline diagnostic checks against isolated session and worker data."""

import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.webgpu import cli, completion, daemon, health, remotes


class HealthTests(unittest.TestCase):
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
        self.log = self.root / "private.log"
        self.row = dict(
            id="private-name",
            pid=os.getpid(),
            port=8765,
            log_file=str(self.log),
            state="failed",
            model="private-model",
            remote="private-worker",
        )
        remotes.profile_path().parent.mkdir(parents=True)
        remotes.profile_path().write_text(
            json.dumps(
                {
                    "private-worker": {
                        "destination": "private-user@private-host"
                    },
                    "offline": {"destination": "offline"},
                }
            )
        )
        self.info = dict(
            version="ygaraty " + health.package_version(),
            native=True,
            backend="metal",
            free_bytes=2**31,
            cached=["private-model"],
        )

    def invoke(self, *args, code=0):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(list(args)), code)
        return out.getvalue()

    def test_all_continues_after_offline_worker(self):
        def probe(profile):
            if profile["destination"] == "offline":
                raise ValueError("private-host timed out")
            return self.info

        with patch.object(remotes, "probe", side_effect=probe):
            data = self.invoke("doctor", "--all", "--json", code=1)
        self.assertNotIn("private-host", data)
        first, second = json.loads(data)["workers"]
        self.assertEqual(first["codes"], ["ssh"])
        self.assertEqual(second["issues"], [])

    def test_storage_and_versions(self):
        info = dict(
            self.info,
            version="ygaraty 0.0.0.1",
            chat_hash="old",
            offline_cache="Disk",
            cache_free_bytes=0,
            available_gib=0.25,
        )
        with patch.object(remotes, "probe", return_value=info):
            data = self.invoke(
                "doctor", "--remote", "private-worker", "--json", code=1
            )
        self.assertEqual(
            set(json.loads(data)["codes"]),
            {"drive", "storage", "memory", "runtime", "chat"},
        )
        self.assertIn("Disk", data)
        self.assertIn("--dry-run", data)

        self.assertIn("CLI versions differ", data)

    def test_same_version_different_files(self):
        info = dict(self.info, runtime_hash="different")
        with patch.object(remotes, "probe", return_value=info):
            data = self.invoke("doctor", "--remote", "private-worker", code=1)
        self.assertIn("Runtime files differ", data)
        self.assertNotIn("CLI versions differ", data)

    def test_errors_follow_partial_line(self):
        self.log.write_text("ready\nErr")

        def exiting(pid):
            with self.log.open("a") as out:
                out.write("or: Bearer private-token\ninfo\nlast failure")
            return False

        with (
            patch.object(
                daemon,
                "load_sessions",
                return_value={self.row["id"]: self.row},
            ),
            patch.object(daemon, "_is_alive", side_effect=exiting),
        ):
            data = self.invoke("logs", "private-name", "--follow", "--errors")
        self.assertEqual(data, "Error: Bearer [redacted]\nlast failure")

    def test_failed_attempt_only_and_anonymous_export(self):
        old = b"Address already in use\n"
        self.log.write_bytes(
            old
            + b"Not a GGUF file /private-data\nOut of memory Bearer private-token\n"
        )
        daemon.record_failure(
            dict(self.row, log_offset=len(old), restart={"key": "private-key"})
        )
        self.assertIn(
            "private-name",
            completion.candidates(["priv", "doctor", "--session"]),
        )
        path = self.root / "report.json"
        with patch.object(remotes, "probe", return_value=self.info) as probe:
            self.invoke("diagnose", "--export", str(path))
            probe.assert_not_called()
            self.assertRaises(
                FileExistsError,
                health.export_report,
                Namespace(export=path, all=False),
            )
            data = self.invoke("doctor", "--session", "8765", "--json", code=1)
            self.assertEqual(
                set(json.loads(data)["codes"]), {"failed", "load", "memory"}
            )
            self.invoke(
                "diagnose", "--all", "--export", str(self.root / "all.json")
            )
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("private", path.read_text())
        self.assertNotIn("private", (self.root / "all.json").read_text())
        self.assertIn(
            "load", json.loads(path.read_text())["sessions"][0]["codes"]
        )

    def test_stale_tunnel(self):
        daemon.save_sessions({"private-name": dict(self.row, state="ready")})
        with (
            patch.object(
                health.socket,
                "create_connection",
                side_effect=ConnectionRefusedError,
            ),
            patch.object(remotes, "probe", return_value=self.info),
        ):
            data = self.invoke("doctor", "--session", "private-name", code=1)
        self.assertIn("ygaraty reconnect private-name", data)

    def test_logs_tail_after_filter(self):
        daemon.record_failure(self.row)
        self.log.write_text(
            "first error\nready\nOSError: address already in use Bearer private-token\ninfo\n"
        )
        data = self.invoke("logs", "private-name", "--errors", "-n", "1")
        self.assertEqual(
            data, "OSError: address already in use Bearer [redacted]\n"
        )
        self.assertEqual(
            self.invoke("logs", "private-name", "--errors", "-n", "0"), ""
        )
        self.assertIn("port", health.session(self.row)["codes"])
