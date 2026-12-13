"""First-run regressions that need neither a GPU nor a network connection."""

import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ygaraty.backends.webgpu import (
    cli,
    daemon,
    diagnostics,
    models_cache,
    status_command,
)
from ygaraty.backends.webgpu.browser_assets import BROWSER_ROOT, CHAT_VENDOR
from ygaraty.backends.webgpu.checkpoints import source
from ygaraty.backends.webgpu.checkpoints.gguf_remote import Header


class PolishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_pair_only_authorizes_the_requested_loopback_sessions(self):
        from urllib.parse import parse_qs, urlsplit

        sessions = {
            str(port): dict(
                id=str(port), pid=port + 1, port=port, state="ready",
                model="/private/path/model", state_file=str(self.root / str(port)),
                chat_url=f"http://127.0.0.1:{port}/chat#key=private-{port}",
            )
            for port in (8765, 8767, 8769)
        }
        sessions["8769"]["no_auth"] = True
        output = io.StringIO()
        with (
            patch.object(daemon, "load_sessions", return_value=sessions),
            patch.object(daemon, "_is_alive", return_value=True),
            patch.dict(os.environ, YGARATY_BACKGROUND_STATE=sessions["8765"]["state_file"]),
            patch.object(daemon.webbrowser, "open") as browser,
            redirect_stdout(output),
        ):
            def discover(host="localhost:8765", client="127.0.0.1"):
                return daemon.local_sessions(host, client)

            self.assertEqual(discover(), [{"port": 8767, "model": "model"}])
            self.assertEqual(discover("example.com:8765"), [])
            self.assertEqual(discover("localhost:8767"), [])
            self.assertEqual(discover(client="192.0.2.1"), [])
            cli.main(["open", "8765", "--with", "8767"])
            link = urlsplit(browser.call_args.args[0])
            self.assertFalse(link.query)
            self.assertEqual(parse_qs(link.fragment), {
                "key": ["private-8765"], "peer": [sessions["8767"]["chat_url"]]
            })
            self.assertNotIn("private", output.getvalue())
            for peer in ("8765", "8769"):
                with self.assertRaises(ValueError):
                    daemon.run_open(SimpleNamespace(target="8765", peer=peer))
            sessions["8767"]["chat_url"] = "http://example.com:8767/chat"
            self.assertEqual(discover(), [])
            with self.assertRaises(ValueError):
                daemon.run_open(SimpleNamespace(target="8765", peer="8767"))
            browser.assert_called_once()

    def test_open_copy_targets_port_and_keeps_secret_on_stdin(self):
        (self.root / "keys").mkdir()
        (self.root / "keys/owner.key").write_text("private+/\n")
        sessions = {
            f"model-{port}": dict(
                id=f"model-{port}", pid=port + 1, port=port,
                workspace=str(self.root), chat_url=f"http://127.0.0.1:{port}/chat",
            )
            for port in (8765, 8767)
        }
        output = io.StringIO()
        with (
            patch.object(daemon, "load_sessions", return_value=sessions),
            patch.object(daemon.platform, "system", return_value="Darwin"),
            patch.object(daemon.shutil, "which", return_value="/usr/bin/pbcopy"),
            patch.object(daemon.subprocess, "run") as run,
            patch.object(daemon.webbrowser, "open") as browser,
            redirect_stdout(output), redirect_stderr(output),
        ):
            cli.main(["open", "8767", "--copy"])
        browser.assert_not_called()
        run.assert_called_once()
        self.assertEqual(run.call_args.args, (["/usr/bin/pbcopy"],))
        self.assertEqual(run.call_args.kwargs["input"], "http://127.0.0.1:8767/chat#key=private%2B%2F")
        self.assertIn("model-8767", output.getvalue())
        self.assertNotIn("private", output.getvalue())

    def test_copy_unavailable_keeps_key_private(self):
        with patch.object(daemon.shutil, "which", return_value=None):
            with self.assertRaisesRegex(ValueError, "Clipboard unavailable") as result:
                daemon.copy_chat_link("http://localhost/chat#key=secret")
        self.assertNotIn("secret", str(result.exception))

    def test_slow_launch_publishes_actual_urls_without_secrets(self):
        path = self.root / "state.json"
        entry = dict(state_file=str(path), chat_url=None)
        with self.assertRaisesRegex(ValueError, "still starting"):
            daemon.chat_link(daemon.current_session(entry))
        keys = self.root / "keys"
        keys.mkdir()
        (keys / "owner.key").write_text("private+/")
        args = SimpleNamespace(keys=keys, model_id="test")
        url = "https://example.org/chat"
        links = dict(chat=url + "#key=private", api="https://example.org/v1")
        with patch.dict(os.environ, YGARATY_BACKGROUND_STATE=str(path)):
            daemon.publish_state(args, links, "loading")
            self.assertEqual(daemon.current_session(entry)["state"], "loading")
            daemon.publish_state(args, links, "ready")
        self.assertNotIn("#key=", path.read_text())
        self.assertEqual(
            daemon.chat_link(daemon.current_session(entry)),
            url + "#key=private%2B%2F",
        )
        self.assertEqual(
            daemon.chat_link(dict(chat_url=url, no_auth=True)), url
        )

    def test_legacy_logs_and_session_list_do_not_print_credentials(self):
        log = self.root / "log"
        log.write_text("https://host/qwen4#family=qwen4&key=secret\n")
        row = dict(
            id="demo",
            chat_url="http://host/chat#key=secret",
            api_url="http://host/v1",
            log_file=str(log),
            pid=1,
        )
        out = io.StringIO()
        with (
            patch.object(daemon, "load_sessions", return_value={"demo": row}),
            redirect_stdout(out),
        ):
            daemon.run_ps(SimpleNamespace(json=True))
            daemon.run_logs(SimpleNamespace(lines=10))
        self.assertNotIn("secret", out.getvalue())

    def test_missing_shard_by_file_and_folder(self):
        path = self.root / "demo-00001-of-00003.gguf"
        path.touch()
        for target in (path, self.root):
            with self.assertRaisesRegex(ValueError, "00002-of-00003"):
                source.discover_local_gguf(target)

    def test_compatible_cached_ngram_skips_wrong_shape(self):
        path = self.root / "Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"
        path.touch()
        cache = self.root / ".cache/ygaraty/models/qwen4-35b-a3b/revision"
        cache.mkdir(parents=True)
        wrong, right = cache / "Qwen4-a.gguf", cache / "Qwen4-b.gguf"
        for f in (wrong, right):
            f.write_bytes(bytes(512))
        header = Header(
            3,
            {
                "general.architecture": "qwen4exp",
                "ple.layers": [1],
                "ple.layer_multipliers": [1, 2],
                "ple.head_offsets": [0],
                "ple.head_vocab_sizes": [2],
                "ple.heads_per_ngram": 1,
                "ple.eos_token_id": 0,
            },
            {"blk.1.ple_key.weight": SimpleNamespace(shape=(128, 32))},
        )

        def read(p):
            if p == path:
                return header
            table = SimpleNamespace(
                kind="Q8_0",
                offset=0,
                nbytes=68,
                shape=(2, 32 if p == right else 64),
            )
            return Header(3, {}, {"per_layer_token_embd.weight": table})

        with (
            patch.object(source, "read_header", side_effect=read),
            patch.object(Path, "home", return_value=self.root),
            patch.dict(os.environ, YGARATY_QWEN4_NGRAM_GGUF=""),
        ):
            self.assertEqual(
                source.discover_local_gguf(path).ngram_gguf, right
            )

    def test_cache_and_preparation_checked_before_download(self):
        tree = [{"type": "file", "path": "demo.gguf", "size": 1 << 30}]
        opener = Mock(return_value=io.BytesIO(json.dumps(tree).encode()))
        with patch(
            "shutil.disk_usage", return_value=SimpleNamespace(free=2 << 30)
        ):
            with self.assertRaisesRegex(ValueError, "Insufficient disk space"):
                source.resolve_hf_repo(
                    "demo/model",
                    cache_root=self.root,
                    workspace=self.root,
                    opener=opener,
                )
        self.assertEqual(opener.call_count, 1)

    def test_chat_assets_are_local_and_include_font_dependencies(self):
        page = BROWSER_ROOT.joinpath("session_chat.html").read_text()
        self.assertNotRegex(page, r'(?:src|href)="https?://')
        for name, mime in CHAT_VENDOR.values():
            path = BROWSER_ROOT.joinpath(name)
            self.assertTrue(path.is_file())
            if mime == "text/css":
                for font in re.findall(r"url\(([^)]+)\)", path.read_text()):
                    self.assertIn("/vendor/" + font, CHAT_VENDOR)

    def test_status_uses_current_workspace_and_endpoint(self):
        (self.root / "keys").mkdir()
        (self.root / "keys/owner.key").write_text("private-key")
        args = SimpleNamespace(
            url=None,
            key=None,
            key_file=None,
            workspace=None,
            insecure=False,
            json=True,
        )
        session = dict(
            id="demo",
            workspace=str(self.root),
            api_url="http://127.0.0.1:8123/v1",
        )
        out = io.StringIO()
        with (
            patch.dict(os.environ, YGARATY_KEY=""),
            patch.object(
                daemon, "load_sessions", return_value={"demo": session}
            ),
            patch.object(
                status_command, "fetch_status", return_value={"state": "ready"}
            ) as fetch,
            redirect_stdout(out),
        ):
            self.assertEqual(status_command.run(args), 0)
            self.assertEqual(
                fetch.call_args.args,
                ("http://127.0.0.1:8123", "private-key", False),
            )
            session["api_url"] = None
            session["model"] = "demo"
            self.assertEqual(status_command.run(args), 3)
            fetch.assert_called_once()
        self.assertNotIn("private-key", out.getvalue())

    def test_native_status_with_slots_and_no_stage(self):
        args = SimpleNamespace(url="http://localhost:8765", key="test", insecure=False, json=False)
        worker = dict(slot=0, ready=False, failed=False, layers=[0, 40])
        status = dict(model="qwen4", workers=[worker])
        session = dict(state="ready", details=dict(warmed=False))

        def fetch(*args, **kwargs):
            return session if kwargs.get("session") else status

        with patch.object(status_command, "fetch_status", side_effect=fetch):
            def check(code, label):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(status_command.run(args), code)
                self.assertIn(label, out.getvalue())

            check(3, "Worker A: not ready")
            worker.update(ready=True)
            check(3, "Worker A: ready")
            session["details"]["warmed"] = True
            check(0, "Worker A: ready")
            status["workers"].append(dict(slot=1, ready=False, failed=True))
            check(3, "Worker B: failed")
            status.update(state="unavailable")
            worker.update(stage="X", state="loading")
            check(3, "workers X loading, B failed")
            args.json = True
            check(3, '"slot": 1')

    def test_choose_session_only_interactively(self):
        sessions = {x: {"id": x} for x in ("demo", "second")}
        with patch("sys.stdin.isatty", return_value=False):
            with self.assertRaisesRegex(ValueError, "Multiple sessions"):
                daemon._resolve_target(sessions, None)
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("sys.stdout.isatty", return_value=True),
            patch("sys.stderr.isatty", return_value=True),
            patch("sys.stdin.readline", return_value="2"),
            patch("sys.stderr.write"),
        ):
            self.assertEqual(
                daemon._resolve_target(sessions, None)["id"], "second"
            )

    def test_inventory_deduplicates_and_reports_incomplete_models(self):
        (self.root / "bundle.json").write_text("{}")
        (self.root / "other").hardlink_to(self.root / "bundle.json")
        (self.root / "stub.part").write_bytes(b"abc")
        with patch.object(
            models_cache,
            "_ygaraty_cache_roots",
            return_value=[("test", self.root)],
        ):
            row = next(models_cache.cache_inventory())
        self.assertEqual(row["bytes"], 5)
        self.assertEqual(row["partials"], [str(self.root / "stub.part")])
        self.assertEqual(row["bundles"], [str(self.root / "bundle.json")])

    def test_available_ram_platform_units(self):
        with (
            patch("platform.system", return_value="Linux"),
            patch.object(
                Path, "read_text", return_value="MemAvailable: 2097152 kB"
            ),
        ):
            self.assertEqual(diagnostics._available_ram_gib(), 2)
        vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 32768.\nPages inactive: 32768."
        with (
            patch("platform.system", return_value="Darwin"),
            patch("subprocess.check_output", return_value=vm),
        ):
            self.assertEqual(diagnostics._available_ram_gib(), 1)
