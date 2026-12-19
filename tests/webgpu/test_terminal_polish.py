"""Interactive presentation, persistence and session boundaries."""

import asyncio
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_terminal_chat import FakeAPI, sse

from ygaraty.backends.webgpu import daemon
from ygaraty.backends.webgpu import terminal_chat as chat
from ygaraty.backends.webgpu.terminal_tools import History, Markdown


class ChatPolishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, XDG_STATE_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def send(self, api, *lines):
        inputs = iter([*lines, "/quit"])
        output = io.StringIO()
        asyncio.run(
            chat.terminal_chat(
                "http://local",
                "private-key",
                model="tiny",
                context=8192,
                links="private-url",
                opener=api,
                read=lambda _: next(inputs),
                write=lambda *a, **kw: print(*a, file=output, **kw),
            )
        )
        return output.getvalue()

    def test_multiline_literal_context_and_clear(self):
        api = FakeAPI(
            sse(
                "**reply**", usage=dict(prompt_tokens=30, completion_tokens=12)
            ),
            sse("ok"),
        )
        out = self.send(
            api,
            "/model",
            "/multi",
            "ignore",
            "/cancel",
            "/multi",
            "/quit",
            "",
            "    code",
            "/send",
            "/last",
            "/clear",
            "next",
        )
        self.assertIn("tiny · context 8,192", out)
        self.assertIn("context 42/8,192 · 8,150 left", out)
        self.assertIn("**reply**", out)
        self.assertNotIn("\033", out)
        first, second = [json.loads(r[2]) for r in api.requests]
        self.assertEqual(first["messages"][0]["content"], "/quit\n\n    code")
        self.assertEqual(len(second["messages"]), 1)
        self.assertFalse(History().root.exists())

    def test_history_private_resume_and_export(self):
        dest = self.root / "my chat.md"
        with patch.object(daemon, "copy_to_clipboard") as copy:
            self.send(
                FakeAPI(sse("answer"), sse("later")),
                "/history on",
                "first",
                "/links",
                "/copy",
                f"/save {dest}",
                "/history off",
                "second",
                f"/save {dest}",
            )
        self.assertEqual(copy.call_args.args[0], "answer")
        (path,) = History().files()
        for file in (dest, path):
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
            self.assertIn("answer", file.read_text())
            self.assertNotIn("private", file.read_text())
            self.assertNotIn("later", file.read_text())
        api = FakeAPI(sse("ok"))
        out = self.send(api, "/resume " + path.stem, "follow up")
        self.assertIn("Resumed 1", out)
        self.assertEqual(
            [m["content"] for m in json.loads(api.requests[0][2])["messages"]],
            ["first", "answer", "follow up"],
        )
        self.assertEqual(History().files(), [path])
        path.write_text('[{"role":"system","content":"unexpected"},{}]')
        self.assertIn("Invalid saved chat", self.send(FakeAPI(), "/resume"))

    def test_switch_uses_only_selected_key_and_fresh_conversation(self):
        original = FakeAPI(sse("secret answer"), sse("again"))
        peer = FakeAPI(sse("other"))
        target = chat.Target(
            "http://127.0.0.1:8000", "peer-key", peer, model="qwen4"
        )
        with patch.object(chat.Target, "managed", return_value=target):
            out = self.send(
                original,
                "private question",
                "/switch coding",
                "/model",
                "next",
                "/switch home",
                "again",
            )
        self.assertIn("Using qwen4", out)
        self.assertEqual(
            peer.requests[0][1]["Authorization"], "Bearer peer-key"
        )
        body = json.loads(peer.requests[0][2])
        self.assertTrue(body["stream_options"]["include_usage"])
        self.assertEqual(
            body["messages"], [{"role": "user", "content": "next"}]
        )
        self.assertEqual(
            len(json.loads(original.requests[1][2])["messages"]), 1
        )

    def test_reject_external_target_before_reading_key(self):
        row = dict(
            id="peer",
            port=8080,
            state="ready",
            chat_url="http://example.org:8080/chat",
        )
        with (
            patch.object(daemon, "load_sessions", return_value={"peer": row}),
            patch.object(daemon, "chat_link") as key,
        ):
            out = self.send(FakeAPI(), "/switch peer")
        self.assertIn("loopback", out)
        key.assert_not_called()

    def test_markdown_across_token_boundaries(self):
        md = Markdown()
        source = "# Title\n- **bold** and `inline`\n```py\nprint(12)\n```\nend"
        output = "".join(md.feed(x) for x in source) + md.feed("", final=True)
        self.assertIn("\033[35mprint", output)
        self.assertIn("\033[33m12", output)
        self.assertEqual(
            re.sub(r"\033\[[0-9;]*m", "", output),
            "Title\n• bold and inline\n─ py\nprint(12)\n─\nend",
        )

    def test_no_color_keeps_raw_markdown_and_stops_spinner(self):
        output = io.StringIO()
        with patch.dict(os.environ, NO_COLOR="1", TERM="xterm"):
            asyncio.run(
                chat._reply(
                    "http://h",
                    "k",
                    [],
                    "id",
                    lambda *a, **kw: print(*a, file=output, **kw),
                    FakeAPI(sse("**ok**\033[31m")),
                    True,
                )
            )
        self.assertIn("Ygaraty · Thinking", output.getvalue())
        self.assertIn("**ok**", output.getvalue())
        self.assertNotIn("\033[31m", output.getvalue())
