import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ygaraty import desktop
from ygaraty.backends.webgpu.hosting import LocalAccess


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = self.root / "session"
        self.keys = self.workspace / "keys"
        self.keys.mkdir(parents=True)
        (self.keys / "owner.key").write_text("private-owner-key\n")
        self.env = patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state")})
        self.env.start()
        self.addCleanup(self.env.stop)

    def _fake_app(self):
        app = self.root / "Toba.app"
        (app / "Contents/MacOS").mkdir(parents=True, exist_ok=True)
        (app / "Contents/MacOS/Toba").touch()
        return app

    def test_announced_workspace_and_latest_contain_only_key_path(self):
        args = SimpleNamespace(workspace=self.workspace, keys=self.keys, host="0.0.0.0", port=9876)
        desktop.record_session(args, "https://tunnel.example/v1")
        text = (self.workspace / desktop.RECORD).read_text()
        self.assertNotIn("private-owner-key", text)
        self.assertEqual(json.loads(text)["url"], "http://127.0.0.1:9876/v1")
        self.assertEqual(desktop.resolve_session(self.workspace), ("http://127.0.0.1:9876/v1", "private-owner-key"))
        with patch("pathlib.Path.cwd", return_value=self.root):
            self.assertEqual(desktop.resolve_session(), desktop.resolve_session(self.workspace))
        self.assertEqual((self.workspace / desktop.RECORD).stat().st_mode & 0o777, 0o600)

    def test_explicit_session_and_tls_validation(self):
        self.assertEqual(desktop.resolve_session(url="https://host.example", key_file=self.keys / "owner.key")[0],
                         "https://host.example/v1")
        with self.assertRaises(ValueError):
            desktop.resolve_session(url="https://host.example")
        with self.assertRaises(ValueError):
            desktop.resolve_session(url="http://host.example", key_file=self.keys / "owner.key")
        with self.assertRaises(ValueError):
            desktop.resolve_session(url="https://host.example/#secret", key_file=self.keys / "owner.key")

    def test_handoff_key_is_not_in_open_arguments(self):
        app = self._fake_app()
        with patch.object(desktop.sys, "platform", "darwin"), patch.object(desktop.subprocess, "run") as run:
            handoff = desktop.open_session("http://localhost:8765/v1", "private-owner-key", app, probe=False)
        self.addCleanup(handoff.unlink, missing_ok=True)
        self.assertEqual(handoff.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("private-owner-key", repr(run.call_args))
        value = json.loads(handoff.read_text())
        self.assertEqual(value["key"], "private-owner-key")
        self.assertFalse(value["no_auth"])
        self.assertGreater(value["expires_at"], desktop.time.time())

    def test_no_auth_session_record_discovery_and_handoff(self):
        no_auth_ws = self.root / "no-auth-session"
        args = SimpleNamespace(workspace=no_auth_ws, keys=None, host="127.0.0.1", port=8765, no_auth=True)
        desktop.record_session(args, "http://127.0.0.1:8765/v1")
        data = json.loads((no_auth_ws / desktop.RECORD).read_text())
        self.assertTrue(data["no_auth"])
        self.assertIsNone(data["key_file"])
        self.assertEqual(desktop.resolve_session(no_auth_ws), ("http://127.0.0.1:8765/v1", None))
        with patch("pathlib.Path.cwd", return_value=self.root):
            self.assertEqual(desktop.resolve_session(), ("http://127.0.0.1:8765/v1", None))

        app = self._fake_app()
        seen_headers = []

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(req, timeout=5):
            seen_headers.append(dict(req.header_items()))
            return _Resp(json.dumps({"data": [{"id": "qwen3-coder-30b"}]}).encode())

        with patch.object(desktop.sys, "platform", "darwin"), \
             patch.object(desktop, "urlopen", side_effect=fake_urlopen), \
             patch.object(desktop.subprocess, "run"):
            handoff = desktop.open_session("http://127.0.0.1:8765/v1", None, app, probe=True)
        self.addCleanup(handoff.unlink, missing_ok=True)
        self.assertEqual(seen_headers, [{}])
        payload = json.loads(handoff.read_text())
        self.assertEqual(payload["key"], desktop.NO_AUTH_KEY)
        self.assertTrue(payload["no_auth"])

    def test_no_auth_requires_loopback(self):
        self.assertEqual(
            desktop.resolve_session(url="http://127.0.0.1:8765", no_auth=True),
            ("http://127.0.0.1:8765/v1", None),
        )
        with self.assertRaisesRegex(ValueError, "loopback"):
            desktop.resolve_session(url="https://host.example", no_auth=True)

    def test_local_access_no_auth_allows_owner_only(self):
        spec = SimpleNamespace(session_id="sess", epoch="ep1")
        clock = SimpleNamespace(unix_seconds=lambda: 1000)
        owner = "o" * 40
        contrib = "c" * 40
        access = LocalAccess(spec, owner, contrib, 1, clock, no_auth=True)
        self.assertTrue(access.is_owner(""))
        self.assertTrue(access.is_owner(desktop.NO_AUTH_KEY))
        self.assertEqual(access.grant(desktop.NO_AUTH_KEY).principal_id, "owner")
        self.assertFalse(access.is_contributor(desktop.NO_AUTH_KEY))
        self.assertTrue(access.is_contributor(contrib))

    def test_unreachable_session_does_not_open_app(self):
        with patch.object(desktop.sys, "platform", "darwin"), \
             patch.object(desktop, "find_app", return_value=self.root), \
             patch.object(desktop, "urlopen", side_effect=OSError("offline")), \
             patch.object(desktop.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "unreachable"):
                desktop.open_session("http://localhost:8765/v1", "secret")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
