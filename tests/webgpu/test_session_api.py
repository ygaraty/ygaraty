"""Background CLI session selection and credential handling."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.webgpu import cli, daemon, launch_screen


class SessionAPITests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.key = Path(tmp.name) / "keys" / "owner.key"
        self.key.parent.mkdir()
        self.key.write_text("test-secret+/=\n")
        self.row = dict(
            id="qwen4-35b-a3b-8765",
            model="qwen4-35b-a3b",
            port=8765,
            pid=123,
            workspace=tmp.name,
            state="ready",
            api_url="http://127.0.0.1:8765/v1",
        )
        self.sessions = {self.row["id"]: self.row}
        self.enterContext(
            patch.object(daemon, "load_sessions", return_value=self.sessions)
        )

    def invoke(self, *args, error=False):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            if error:
                with self.assertRaises(SystemExit) as exc:
                    cli.main(list(args))
                self.assertNotEqual(exc.exception.code, 0)
            else:
                self.assertEqual(cli.main(list(args)), 0)
        return out.getvalue()

    def test_mask_and_explicit_reveal(self):
        output = self.invoke("api", "qwen4")
        self.assertIn(self.row["api_url"], output)
        self.assertIn("Model     qwen4\n", output)
        self.assertIn("--copy-key", output)
        self.assertNotIn("test-secret", output)
        self.assertEqual(
            self.invoke("api", "8765", "--show-key"), "test-secret+/=\n"
        )

    def test_clipboard(self):
        with patch.object(daemon, "copy_to_clipboard") as copy:
            for flag, value in (
                ("--copy-key", "test-secret+/="),
                ("--copy-url", self.row["api_url"]),
            ):
                self.assertNotIn("test-secret", self.invoke("api", flag))
                self.assertEqual(copy.call_args.args[0], value)
        self.invoke("api", "--copy-key", "--show-key", error=True)

    def test_unavailable_key_and_no_auth(self):
        self.key.unlink()
        self.assertIn(
            "Owner key unavailable",
            self.invoke("api", "--show-key", error=True),
        )
        self.row["no_auth"] = True
        self.assertIn("Not required", self.invoke("api"))
        self.assertIn(
            "No API key", self.invoke("api", "--copy-key", error=True)
        )
        self.row["api_url"] = None
        self.assertIn("ygaraty status", self.invoke("api", error=True))

    def test_stop_by_name_requires_unique_session(self):
        other = dict(self.row, port=8767, pid=456, id="qwen4-35b-a3b-8767")
        self.sessions[other["id"]] = other
        with (
            patch.object(daemon, "_stop_entry") as stop,
            patch.object(daemon, "unregister_session"),
        ):
            output = self.invoke("stop", "qwen4", error=True)
            self.assertIn(other["id"], output)
            stop.assert_not_called()
            self.invoke("stop", "8767")
            stop.assert_called_once_with(other)
            del self.sessions[other["id"]]
            self.invoke("stop", "qwen4")
            self.assertEqual(stop.call_args.args[0], self.row)

    def test_background_summary_is_plain_and_distinguishes_browser_mode(self):
        for auto in (False, True):
            with redirect_stdout(io.StringIO()) as out:
                launch_screen.background_summary(self.row, open_chat=auto)
            text = out.getvalue()
            self.assertNotIn("\033", text)
            self.assertIn("ygaraty api " + self.row["id"], text)
            self.assertEqual("Opens automatically" in text, auto)
            self.assertEqual("ygaraty open" in text, not auto)
