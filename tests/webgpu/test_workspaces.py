"""Local workspace discovery, accounting and deletion with disposable roots."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.webgpu import cli, workspaces


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "runs"
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "YGARATY_WORKSPACE_ROOT": str(self.root),
                    "YGARATY_SESSIONS_FILE": str(
                        self.root.parent / "sessions.json"
                    ),
                },
            )
        )
        self.busy = self.enterContext(
            patch.object(workspaces.cache_peer, "busy", return_value=False)
        )
        self.one = self.create("demo/first")
        self.two = self.create("demo/second")
        self.piece = Path("model/pieces") / ("a" * 64 + ".bin")
        (self.one / self.piece).write_bytes(b"shared")
        os.link(self.one / self.piece, self.two / self.piece)

    def create(self, name):
        path = self.root / name
        (path / "keys").mkdir(parents=True)
        for key in ("owner.key", "contributor.key"):
            (path / "keys" / key).write_bytes(b"secret")
        (path / "model/pieces").mkdir(parents=True)
        return path

    def invoke(self, *args, status=0):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            try:
                code = cli.main(["workspace", *args])
            except SystemExit as error:
                code = error.code
        self.assertEqual(code, status, out.getvalue())
        self.assertNotIn("secret", out.getvalue())
        return out.getvalue()

    def test_list_and_preview_count_links_once(self):
        result = json.loads(self.invoke("list", "--json"))
        self.assertEqual(result["reclaimable_bytes"], 30)
        self.assertEqual(
            [r["shared_bytes"] for r in result["workspaces"]], [6, 6]
        )
        self.assertIn(
            "12 B estimated", self.invoke("clear", "demo/first", "--dry-run")
        )
        self.assertTrue(self.one.exists())
        self.assertIn(
            "30 B estimated", self.invoke("clear", "--all", "--dry-run")
        )

    def test_one_then_model_preserves_other_links_and_external_files(self):
        external = self.root.parent / "backup"
        os.link(self.two / self.piece, external)
        result = json.loads(
            self.invoke("clear", "demo/first", "--yes", "--json")
        )
        self.assertEqual(result["removed"], 1)
        self.assertFalse(self.one.exists())
        self.assertEqual((self.two / self.piece).read_bytes(), b"shared")
        self.assertIn("12 B estimated", self.invoke("clear", "demo", "--yes"))
        self.assertEqual(external.read_bytes(), b"shared")
        self.assertFalse(self.two.exists())

    def test_unknown_files_links_and_unrelated_paths_survive(self):
        (self.one / "notes").write_text("private")
        (self.two / "state").symlink_to(self.one, target_is_directory=True)
        (self.root / "alias").symlink_to(
            self.one.parent, target_is_directory=True
        )
        (self.root / "demo/unrelated").mkdir()
        self.assertIn("skipped", self.invoke("clear", "--yes", status=1))
        self.assertEqual((self.one / "notes").read_text(), "private")
        self.assertTrue((self.two / "state").is_symlink())
        self.assertTrue((self.root / "demo/unrelated").exists())
        self.invoke("clear", "../demo", "--yes", status=1)

    def test_busy_or_unconfirmed_never_deletes(self):
        self.busy.return_value = True
        self.assertIn("busy", self.invoke("clear", "--yes", status=1))
        self.busy.return_value = False
        with patch("sys.stdin.isatty", return_value=False):
            self.invoke("clear", status=1)
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", return_value=""),
        ):
            self.assertIn("Cancelled", self.invoke("clear"))
        self.invoke("clear", "--json", status=1)
        self.assertTrue(self.one.exists())

    def test_empty_target_does_not_select_all(self):
        self.invoke("clear", "", "--yes", status=1)
        self.assertTrue(self.one.exists())

    def test_live_session_prevents_cleanup(self):
        with patch.object(
            workspaces.daemon,
            "load_sessions",
            return_value={"demo": {"pid": os.getpid()}},
        ):
            self.assertIn("busy", self.invoke("clear", "--yes", status=1))
        self.assertTrue(self.one.exists())

    def test_legacy_coordinator_and_unknown_folder(self):
        legacy = self.create("legacy/session/coordinator")
        (legacy / "model/pieces").rmdir()
        (legacy / "model").rmdir()
        (legacy / "keys/contributor.url").touch()
        (self.two / "private").mkdir()
        result = json.loads(
            self.invoke("clear", "--all", "--yes", "--json", status=1)
        )
        self.assertEqual(result["removed"], 2)
        self.assertFalse(legacy.exists())
        self.assertTrue((self.two / "private").exists())

    def test_recheck_after_confirmation(self):
        def changed(prompt):
            (self.one / "ygaraty.log").touch()
            return "y"

        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", changed),
        ):
            self.assertIn("changed", self.invoke("clear", status=1))
        self.assertTrue(self.one.exists())
        self.assertTrue(self.two.exists())
