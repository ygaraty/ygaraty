"""End-user commands with deterministic hardware, downloads and chat streams."""

import asyncio
import contextlib
import io
import json
import signal
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from test_terminal_chat import FakeAPI, sse

from ygaraty.backends import progress
from ygaraty.backends.webgpu import catalog, diagnostics, terminal_chat
from ygaraty.backends.webgpu.checkpoints import source
from ygaraty.cli import main


class CatalogTests(unittest.TestCase):
    def test_list_doctor_and_info_agree_offline(self):
        with (
            patch.object(diagnostics, "_system_ram_gib", return_value=16),
            patch("urllib.request.urlopen", side_effect=AssertionError("network")),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main(["models", "list", "--json"]), 0)
            rows = json.loads(output.getvalue())
            best, = [r for r in rows if r["recommended_by_ram"]]
            self.assertEqual(best["model"], diagnostics.collect_doctor_report()["recommended_model"])
            self.assertEqual(best["ram_fit"], "fits")
            self.assertTrue(all(row["download_bytes"] > 0 for row in rows))
            self.assertIn("tight", [row["ram_fit"] for row in self.rows(24)])
            self.assertIn("over", [row["ram_fit"] for row in rows])
            info = catalog.model_info(best["model"])
            self.assertEqual(best["estimated_ram_bytes"], info["estimated_ram_bytes"])

    def rows(self, ram):
        rows = catalog.catalog()
        catalog.recommendations(rows, ram)
        return rows

    def test_unknown_and_low_ram_do_not_claim_fit(self):
        for ram, fit in [(None, "unknown"), (0.5, "over")]:
            for row in self.rows(ram):
                self.assertEqual(row["ram_fit"], fit)
                self.assertFalse(row["recommended_by_ram"])

    def test_context_and_slots_scale_state_only(self):
        base = catalog.model_info("s5-nano", 4096, 1)
        bigger = catalog.model_info("s5-nano", 8192, 2)
        self.assertEqual(bigger["state_bytes"], base["state_bytes"] * 4)
        self.assertEqual(bigger["estimated_ram_bytes"] - base["estimated_ram_bytes"],
                         3 * base["state_bytes"])
        self.assertEqual(catalog.model_info("qwen4-35b-a3b")["context"], 32768)
        with self.assertRaisesRegex(ValueError, "Qwen4"):
            catalog.model_info("qwen4-35b-a3b", slots=3)


class StartupTests(unittest.TestCase):
    def test_progress_in_terminal_only(self):
        with contextlib.redirect_stderr(io.StringIO()) as output:
            progress.transfer(5, 10, 1)
            self.assertEqual(output.getvalue(), "")
            output.isatty = lambda: True
            progress.transfer(5, 10, 1)
            self.assertIn("\r", output.getvalue())
            self.assertIn("50%", output.getvalue())
            self.assertIn("MB/s", output.getvalue())

    def test_short_download_keeps_partial_then_resumes(self):
        def response(data, size, status):
            stream = io.BytesIO(data)
            stream.headers = {"Content-Length": str(size)}
            stream.status = status
            return stream

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as log:
            dest = Path(tmp) / "demo.gguf"
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                source._download_hf_file("org/model", dest.name, dest,
                                         opener=lambda *a, **k: response(b"ab", 4, 200))
            self.assertFalse(dest.exists())

            def resume(request, timeout):
                self.assertEqual(request.get_header("Range"), "bytes=2-")
                return response(b"cd", 2, 206)

            source._download_hf_file("org/model", dest.name, dest, opener=resume)
            self.assertEqual(dest.read_bytes(), b"abcd")
            self.assertIn("Resuming", log.getvalue())
            self.assertNotIn("\r", log.getvalue())

    def test_partial_shards_are_not_cache_hits(self):
        first = Path("demo-Q4_K_M-00001-of-00002.gguf")
        second = Path("demo-Q4_K_M-00002-of-00002.gguf")
        self.assertEqual(source._group_gguf_paths([first]), [])
        self.assertEqual(source._group_gguf_paths([first, second])[0][2], (first, second))

    def test_local_metadata_wins_and_download_is_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text("{}")
            data = io.BytesIO(b"{}")
            data.headers = {"Content-Length": "2"}
            with (
                patch.object(source, "hf_cache_root", return_value=root / "cache"),
                patch("urllib.request.urlopen", return_value=data) as get,
            ):
                for _ in range(2):
                    paths = source.checkpoint_metadata(root, "org/base", quiet=True)
                    self.assertEqual(paths[0], config)
                    self.assertEqual(paths[1].read_text(), "{}")
                get.assert_called_once()
                self.assertFalse((root / "tokenizer.json").exists())


class ChatTests(unittest.TestCase):
    def test_retry_undo_metrics_and_reset(self):
        api = FakeAPI(sse("partial", finish=False), sse("ok"), sse("two"), sse("new"))
        lines = iter(["/metrics", "first", "/retry", "/last", "/undo",
                      "second", "/new", "third", "/exit"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = asyncio.run(terminal_chat.terminal_chat(
                "http://local", "owner", read=lambda _: next(lines), opener=api
            ))
        self.assertEqual(result, "quit")
        text = output.getvalue()
        self.assertIn("/retry", text)
        self.assertIn("s total", text)
        self.assertNotIn("[TTFT", text)
        bodies = [json.loads(body) for _, _, body in api.requests]
        self.assertEqual([b["messages"][0]["content"] for b in bodies],
                         ["first", "first", "second", "third"])
        self.assertTrue(all(len(b["messages"]) == 1 for b in bodies))

    def test_interrupt_restores_signal_and_cancels_the_right_request(self):
        cancelled = threading.Event()
        ready = threading.Event()
        original = signal.getsignal(signal.SIGINT)
        calls = []

        class Reply(io.BytesIO):
            headers = {"X-Request-ID": "my-turn"}

            def __iter__(self):
                ready.set()
                cancelled.wait(2)
                return super().__iter__()

        def opener(request, timeout):
            if request.get_method() == "POST" and request.full_url.endswith("/cancel"):
                calls.append(request.full_url)
                cancelled.set()
                return io.BytesIO()
            return Reply(sse("late text").getvalue())

        async def run():
            task = asyncio.create_task(terminal_chat._reply(
                "http://local", "key", [], "chat", print, opener, True
            ))
            self.assertTrue(await asyncio.to_thread(ready.wait, 2))
            handler = signal.getsignal(signal.SIGINT)
            self.assertIsNot(handler, original)
            handler(signal.SIGINT, None)
            self.assertIsNone(await task)
            self.assertTrue(await asyncio.to_thread(cancelled.wait, 2))

        with contextlib.redirect_stdout(io.StringIO()) as out:
            asyncio.run(run())
        self.assertNotIn("late text", out.getvalue())
        self.assertEqual(calls, ["http://local/v1/requests/my-turn/cancel"])
        self.assertIs(signal.getsignal(signal.SIGINT), original)
