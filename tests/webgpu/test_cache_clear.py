"""Destructive operations are confined to disposable cache roots."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ygaraty.backends.webgpu import (
    cache_peer,
    cli,
    completion,
    daemon,
    remotes,
)


class ClearTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.home / ".cache/ygaraty"
        self.env = self.enterContext(
            patch.dict(
                os.environ,
                {
                    "HOME": str(self.home),
                    "YGARATY_HF_CACHE_DIR": "",
                    "YGARATY_NATIVE_CACHE_DIR": "",
                    "HF_HOME": str(self.home / "hf-shared"),
                    "HF_HUB_CACHE": "",
                    "YGARATY_SESSIONS_FILE": str(self.base / "sessions.json"),
                    "XDG_CONFIG_HOME": str(self.home / "config"),
                },
            )
        )
        self.busy = self.enterContext(
            patch.object(cache_peer, "busy", return_value=False)
        )
        self.model = self.put("hf/org--model/a.gguf")
        self.part = self.put("hf/org--model/q/b.gguf.part")
        self.profile = {"destination": "studio"}
        self.enterContext(
            patch.object(
                remotes, "profiles", return_value={"studio": self.profile}
            )
        )

    def put(self, relative):
        path = self.base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0123456789")
        return path

    def invoke(self, *args, code=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(out):
            try:
                result = cli.main(["cache", "clear", *args])
            except SystemExit as exc:
                result = exc.code
        self.assertEqual(result, code, out.getvalue())
        return out.getvalue()

    def test_preview_cancel_and_confirm(self):
        self.assertIn("clear", completion.candidates(["cl", "cache"]))
        self.assertEqual(
            completion.candidates(["st", "cache", "clear", "--remote"]),
            ["studio"],
        )
        text = self.invoke("--dry-run")
        self.assertIn("Local · 20 B · 2 files", text)
        self.assertIn("hf/org--model (partial) · 1 file", text)
        self.assertIn("nothing removed", text)
        with patch("sys.stdin.isatty", return_value=False):
            self.invoke(code=1)
        with patch("sys.stdin.isatty", return_value=True):
            with patch("builtins.input", return_value=""):
                self.assertIn("Cancelled", self.invoke())
            self.assertTrue(self.model.is_file())
            with patch("builtins.input", return_value="y"):
                self.assertIn("Removed 2 files · 20 B", self.invoke())
        self.assertFalse(self.part.exists())
        self.assertFalse(self.model.exists())
        self.assertIn("No eligible", self.invoke())

    def test_only_cache_artifacts_including_external_root(self):
        external = self.home / "external"
        (self.base / "hf").rename(external)
        (self.base / "hf").symlink_to(external, target_is_directory=True)
        kept = [
            self.put(p)
            for p in (
                "hf/org--model/notes.md",
                "hf/org--model/key.json",
                "remote/backup/keys/owner.key",
                "runs/example/model/a.gguf",
                "hf/workspace/keys/owner.key",
                "hf/workspace/saved.gguf",
                "stages/unknown.gguf",
                "models/example/data.txt",
                "native/manual.sh",
                "profiles/example.json",
                "runs.sqlite3",
            )
        ]
        shared = self.put(
            self.home / "hf-shared/hub/models--test/snapshots/1/a.gguf"
        )
        (external / "org--model/link.gguf").symlink_to(shared)
        (external / "alias").symlink_to(
            shared.parent, target_is_directory=True
        )
        os.link(shared, external / "org--model/hard.gguf")
        remove = [
            self.put(p)
            for p in (
                "models/example/mmproj.gguf",
                "hf-internal/org--repo/x.gguf",
                "hf/org--model/config.json",
                "native/" + ("0" * 64) + "/ygaraty-agent",
                "stages/" + ("a" * 64) + ".gguf",
                "stages/" + ("b" * 64) + ".part",
            )
        ]
        data = json.loads(self.invoke("--yes", "--json"))
        self.assertEqual(data["removed"], len(remove) + 2)
        self.assertEqual(data["estimated_bytes"], data["removed_bytes"])
        self.assertTrue(all(path.is_file() for path in [*kept, shared]))
        self.assertTrue(all(not path.exists() for path in remove))
        self.assertTrue((self.base / "hf").is_symlink())
        self.assertTrue((external / "org--model/link.gguf").is_symlink())

    def test_protect_hub_and_changed_snapshot(self):
        os.environ["HF_HUB_CACHE"] = str(self.base / "hf")
        self.assertIn("protected", self.invoke("--yes"))
        os.environ["HF_HUB_CACHE"] = ""

        def changed(prompt):
            self.model.write_text("changed")
            return "yes"

        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=changed),
        ):
            self.assertIn("Preview again", self.invoke(code=1))
        self.assertEqual(self.model.read_text(), "changed")
        self.assertTrue(self.part.exists())

    def test_busy_before_or_after_preview(self):
        self.busy.return_value = True
        self.assertIn("Active", self.invoke("--yes", code=1))
        self.busy.side_effect = [False, False, True]
        self.assertIn("changed", self.invoke("--yes", code=1))
        self.assertTrue(self.model.exists())
        with (
            patch.object(
                daemon,
                "load_sessions",
                return_value={"chat": dict(pid=os.getpid(), remote="studio")},
            ),
            patch.object(subprocess, "run") as run,
        ):
            self.assertIn(
                "Active managed",
                self.invoke("--remote", "studio", "--yes", code=1),
            )
            run.assert_not_called()

    def test_ssh_scope_and_all(self):
        remote = self.home / "separate"
        weight = self.put(remote / "org--remote/cache.gguf")
        requests = []

        def execute(cmd, **options):
            self.assertIn("studio", cmd)
            payload = json.loads(options["input"])
            requests.append(payload)
            self.assertEqual(list(payload), ["confirm"])
            with patch.object(
                cache_peer, "roots", return_value={"hf": remote}
            ):
                return SimpleNamespace(
                    stdout=json.dumps(cache_peer.clean(**payload))
                )

        with patch.object(subprocess, "run", side_effect=execute):
            info = json.loads(self.invoke("--all", "--dry-run", "--json"))
            self.assertEqual(info["estimated_bytes"], 30)
            self.assertEqual(
                [x["remote"] for x in info["hosts"]], [None, "studio"]
            )
            self.assertEqual(requests, [{"confirm": None}])
            self.assertTrue(weight.is_file())
            self.invoke("--remote", "studio", "--yes")
            self.assertFalse(weight.exists())
            self.assertTrue(self.model.exists())
            self.assertEqual(len(requests[-1]["confirm"]), 64)
        with patch.object(
            subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired("secret", 1),
        ):
            data = self.invoke("--all", "--dry-run", code=1)
            self.assertNotIn("secret", data)
            self.assertIn("Skipped", data)
        self.invoke("--remote", "missing", "--yes", code=1)
        self.invoke("--remote", "studio", "--all", "--yes", code=2)
        self.assertTrue(self.model.exists())


class ProcessTests(unittest.TestCase):
    def test_busy_detection(self):
        for command in [
            "python -m ygaraty run a",
            "/bin/ygaraty pull b",
            "python3 -B -c _download_fd = 1",
            "python -m ygaraty join --runtime native",
            "/tmp/ygaraty-agent --serve",
            "ygaraty history rerun abc",
        ]:
            with (
                self.subTest(command=command),
                patch.object(
                    subprocess,
                    "check_output",
                    return_value="999999 " + command,
                ),
            ):
                self.assertTrue(cache_peer.busy())
        with patch.object(
            subprocess,
            "check_output",
            return_value="999999 ygaraty cache clear",
        ):
            self.assertFalse(cache_peer.busy())
