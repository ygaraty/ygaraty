"""Unit tests for Phase 1 (CLI + native auto-build) and Phase 2 (HF/local source)."""

import argparse
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.native import native_build
from ygaraty.backends.webgpu import contributors, launch, model_registry
from ygaraty.backends.webgpu.checkpoints import source


class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class NativeBuildTests(unittest.TestCase):
    def test_source_digest_is_deterministic_and_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.c").write_text("int main(){return 0;}")
            d1 = native_build.source_digest(("a.c",), root=root)
            d2 = native_build.source_digest(("a.c",), root=root)
            self.assertEqual(d1, d2)
            self.assertEqual(len(d1), 12)
            (root / "a.c").write_text("int main(){return 1;}")
            d3 = native_build.source_digest(("a.c",), root=root)
            self.assertNotEqual(d1, d3)

    def test_detect_backend_explicit_and_env(self):
        self.assertEqual(native_build.detect_backend("webgpu"), "webgpu")
        self.assertEqual(native_build.detect_backend("c-wgpu"), "webgpu")
        self.assertEqual(native_build.detect_backend("metal"), "metal")
        self.assertEqual(native_build.detect_backend("vulkan"), "vulkan")
        with self.assertRaises(ValueError):
            native_build.detect_backend("cuda")

    def test_ensure_native_stage_uses_cached_library_without_rebuilding(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            digest = native_build.source_digest(native_build.METAL_SOURCES)
            cached_dir = cache / f"metal-{digest}"
            cached_dir.mkdir(parents=True)
            cached_lib = cached_dir / "libqwen4_metal_stage.dylib"
            cached_lib.write_bytes(b"mach-o")
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(native_build, "_has_metal_toolchain", return_value=True),
                patch("subprocess.run") as run_mock,
            ):
                os.environ.pop("YGARATY_QWEN4_METAL_STAGE", None)
                art = native_build.ensure_native_stage("metal", cache_root=cache, quiet=True)
                self.assertIsNotNone(art)
                self.assertEqual(art.backend, "metal")
                self.assertEqual(art.library, cached_lib)
                run_mock.assert_not_called()


class ModelSourceTests(unittest.TestCase):
    def test_parse_model_ref_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "model.gguf"
            f.write_bytes(b"GGUF")
            self.assertEqual(source.parse_model_ref(str(f)).kind, "local_file")
            self.assertEqual(source.parse_model_ref(str(root)).kind, "local_dir")
            r_dir_q = source.parse_model_ref(f"{root}:IQ2_S")
            self.assertEqual(r_dir_q.kind, "local_dir")
            self.assertEqual(r_dir_q.quant, "IQ2_S")

        r1 = source.parse_model_ref("unsloth/Qwen4-35B-A3B-GGUF:IQ2_S")
        self.assertEqual((r1.kind, r1.target, r1.quant), ("hf_repo", "unsloth/Qwen4-35B-A3B-GGUF", "IQ2_S"))

        r2 = source.parse_model_ref("hf://unsloth/Qwen4-35B-A3B-GGUF/IQ2_S/shard-00001-of-00002.gguf")
        self.assertEqual(r2.kind, "hf_repo")
        self.assertEqual(r2.target, "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertEqual(r2.filename, "IQ2_S/shard-00001-of-00002.gguf")

        r3 = source.parse_model_ref("qwen4-35b-a3b")
        self.assertEqual(r3.kind, "registry")

    def test_appledouble_files_are_not_weights_or_projectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "Qwen3.5-0.8B-Q4_K_M.gguf"
            projector = root / "mmproj-BF16.gguf"
            for name in (model.name, projector.name, "ngram-Q8_0.gguf",
                         "Qwen4-IQ2_S-00001-of-00002.gguf"):
                (root / ("._" + name)).write_bytes(b"metadata")
            with self.assertRaisesRegex(ValueError, "No .gguf model files"):
                source.discover_local_gguf(root)
            with self.assertRaisesRegex(ValueError, "macOS metadata"):
                source.discover_local_gguf(root / ("._" + model.name))
            self.assertIsNone(source.find_mmproj_gguf(root))
            model.write_bytes(b"GGUF")
            projector.write_bytes(b"GGUF")
            for quant in (None, "Q4_K_M"):
                layout = source.discover_local_gguf(root, quant)
                self.assertEqual(layout.gguf, model.resolve())
                self.assertIsNone(layout.ngram_gguf)
            self.assertEqual(source.find_mmproj_gguf(root), projector.resolve())

    def test_discover_local_gguf_splits_quants_and_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s1 = root / "Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf"
            s2 = root / "Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf"
            q4 = root / "Qwen4-35B-A3B-Q4_K_M.gguf"
            mtp = root / "mtp-Qwen4-35B-A3B-Q4_0.gguf"
            dflash = root / "dflash"
            dflash.mkdir()
            (dflash / "config.json").write_text("{}")
            (dflash / "model.safetensors").write_bytes(b"sf")
            for p in (s1, s2, q4, mtp):
                p.write_bytes(b"stub")

            # Ambiguous without --quant
            with self.assertRaisesRegex(ValueError, "Multiple GGUF quantizations"):
                source.discover_local_gguf(root)

            layout = source.discover_local_gguf(root, quant="IQ2_S")
            self.assertEqual(layout.gguf, s1.resolve())
            self.assertEqual(layout.shards, (s1.resolve(), s2.resolve()))
            self.assertEqual(layout.quant, "IQ2_S")
            self.assertEqual(layout.mtp_gguf, mtp.resolve())
            self.assertEqual(layout.dflash_dir, dflash.resolve())

    def test_resolve_hf_repo_reuses_hf_home_and_downloads_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Reuse existing HF_HOME snapshot without network
            hf_home = root / "hf_home"
            snap = hf_home / "hub" / "models--org--demo" / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            (snap / "demo-IQ2_S.gguf").write_bytes(b"cached")
            with patch.dict(os.environ, {"HF_HOME": str(hf_home)}):
                layout = source.resolve_hf_repo("org/demo", quant="IQ2_S", opener=lambda *a, **k: self.fail("should not hit network"))
                self.assertEqual(layout.gguf, (snap / "demo-IQ2_S.gguf").resolve())

            # 2. Download split shards via mocked HF API
            tree_payload = json.dumps([
                {"type": "file", "path": "IQ2_S/demo-IQ2_S-00001-of-00002.gguf"},
                {"type": "file", "path": "IQ2_S/demo-IQ2_S-00002-of-00002.gguf"},
                {"type": "file", "path": "Q4_K_M/demo-Q4_K_M.gguf"},
            ]).encode()

            def fake_open(req, timeout=30):
                if "/api/models/" in req.full_url:
                    return _FakeResponse(tree_payload)
                return _FakeResponse(b"shard-bytes")

            cache = root / "yg_hf"
            with patch.dict(os.environ, {"HF_HOME": str(root / "empty_hf")}):
                layout = source.resolve_hf_repo("org/split-demo", quant="IQ2_S", cache_root=cache, opener=fake_open, quiet=True)
                self.assertEqual(len(layout.shards), 2)
                self.assertEqual(layout.gguf.name, "demo-IQ2_S-00001-of-00002.gguf")
                self.assertEqual(layout.gguf.read_bytes(), b"shard-bytes")

    def test_registry_includes_qwen4_hf_source(self):
        reg = model_registry.load()
        self.assertIn("qwen4-35b-a3b", reg.models)
        q4 = reg.models["qwen4-35b-a3b"]
        self.assertEqual(q4.family, "qwen4")
        self.assertIsNotNone(q4.hf)
        self.assertEqual(q4.hf.quant, "IQ2_S")


class GeneralCliTests(unittest.TestCase):
    def test_run_subcommand_sets_single_worker_local_defaults(self):
        top = argparse.ArgumentParser()
        subs = top.add_subparsers(dest="command")
        launch.add_parser(subs)
        launch.add_run_parser(subs)
        args = top.parse_args([
            "run",
            "unsloth/Qwen4-35B-A3B-GGUF:IQ2_S",
            "--max-tokens",
            "4096",
            "--backend",
            "metal",
            "--speculative",
            "off",
        ])
        self.assertEqual(args.model_pos, "unsloth/Qwen4-35B-A3B-GGUF:IQ2_S")
        self.assertEqual(args.contributors, 1)
        self.assertTrue(args.local_worker)
        self.assertTrue(args.warmup)
        self.assertEqual(args.generate, 4096)
        self.assertEqual(args.backend, "metal")
        self.assertEqual(args.speculative, "off")

    def test_join_qwen4_works_without_runtime_or_native_library(self):
        top = argparse.ArgumentParser()
        subs = top.add_subparsers(dest="command")
        contributors.add_parser(subs)
        url = "https://192.0.2.20:18888/qwen4#family=qwen4&key=" + "a" * 40
        args = top.parse_args([
            "join",
            url,
            "--model",
            "unsloth/Qwen4-35B-A3B-GGUF:IQ2_S",
            "--backend",
            "vulkan",
            "--slot",
            "0",
        ])
        cmd = contributors.command(args)
        self.assertIn("ygaraty.backends.native.qwen4_contributor", cmd)
        self.assertIn("--backend", cmd)
        self.assertIn("vulkan", cmd)
        self.assertNotIn("--native-library", cmd)

    def test_contribute_help_hides_low_level_tuning_flags(self):
        top = argparse.ArgumentParser()
        subs = top.add_subparsers(dest="command")
        p = contributors.add_parser(subs)
        buf = io.StringIO()
        with redirect_stdout(buf):
            p.print_help()
        text = buf.getvalue()
        self.assertIn("--model", text)
        self.assertIn("--backend", text)
        self.assertNotIn("--moe-batch-size", text)
        self.assertNotIn("--tensor-io", text)
        self.assertNotIn("--dawn-option", text)

    def test_no_auth_flag_parses_on_launch_and_run(self):
        top = argparse.ArgumentParser()
        subs = top.add_subparsers(dest="command")
        launch.add_parser(subs)
        launch.add_run_parser(subs)
        args = top.parse_args(["run", "qwen4-35b-a3b", "--no-auth"])
        self.assertTrue(args.no_auth)


class ToolCallingTests(unittest.TestCase):
    def test_prepare_messages_and_parse_tool_calls(self):
        from ygaraty.backends.native.qwen4_tools import (
            parse_tool_calls,
            prepare_messages_with_tools,
        )

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        msgs = [
            {"role": "user", "content": "Weather in Lisbon?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Lisbon"}'},
                    }
                ],
            },
            {"role": "tool", "content": '{"temp_c": 22}'},
        ]
        prepared = prepare_messages_with_tools(msgs, tools=tools)
        self.assertEqual(prepared[0]["role"], "system")
        self.assertIn("<tools>", prepared[0]["content"])
        self.assertIn("get_weather", prepared[0]["content"])
        self.assertIn("<tool_call>", prepared[2]["content"])
        self.assertIn("<tool_response>", prepared[3]["content"])

        raw = 'Let me check.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lisbon"}}\n</tool_call>'
        clean, calls = parse_tool_calls(raw)
        self.assertEqual(clean, "Let me check.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["type"], "function")
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Lisbon"})


class LoopbackHttpAndDaemonTests(unittest.TestCase):
    def test_qwen4_invitation_allows_http_on_loopback_only(self):
        from ygaraty.backends.native.qwen4_contributor import invitation

        key = "k" * 40
        url, parsed_key = invitation(f"http://127.0.0.1:8765/qwen4#family=qwen4&key={key}")
        self.assertEqual(url, "http://127.0.0.1:8765")
        self.assertEqual(parsed_key, key)
        url2, _ = invitation(f"http://localhost:8765/qwen4#family=qwen4&key={key}")
        self.assertEqual(url2, "http://localhost:8765")
        with self.assertRaises(ValueError):
            invitation(f"http://192.168.2.119:8765/qwen4#family=qwen4&key={key}")
        url3, _ = invitation(f"https://192.168.2.119:8765/qwen4#family=qwen4&key={key}")
        self.assertEqual(url3, "https://192.168.2.119:8765")

    def test_daemon_registry_ps_logs_and_bg_command(self):
        from ygaraty.backends.webgpu import daemon

        cmd = daemon.strip_bg_flags(["run", "qwen4-35b-a3b", "--bg", "--port", "8765"])
        self.assertNotIn("--bg", cmd)
        self.assertIn("--no-terminal-chat", cmd)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sf = root / "sessions.json"
            logf = root / "ygaraty.log"
            logf.write_text("line1\nline2\nready\n")
            with patch.dict(os.environ, {"YGARATY_SESSIONS_FILE": str(sf)}):
                daemon.register_session(
                    dict(
                        id="qwen4-8765",
                        pid=os.getpid(),
                        model="qwen4-35b-a3b",
                        host="127.0.0.1",
                        port=8765,
                        chat_url="http://127.0.0.1:8765/chat#key=abc",
                        api_url="http://127.0.0.1:8765/v1",
                        workspace=str(root),
                        log_file=str(logf),
                        started_at=1700000000,
                    )
                )
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = daemon.run_ps(argparse.Namespace(json=True))
                self.assertEqual(rc, 0)
                rows = json.loads(buf.getvalue())
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["id"], "qwen4-8765")

                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc = daemon.run_logs(argparse.Namespace(target="qwen4-8765", lines=2, follow=False))
                self.assertEqual(rc, 0)
                self.assertEqual(buf2.getvalue().strip().splitlines(), ["line2", "ready"])

                buf3 = io.StringIO()
                with patch("webbrowser.open") as wb, redirect_stdout(buf3):
                    rc = daemon.run_open(argparse.Namespace(target=None))
                self.assertEqual(rc, 0)
                wb.assert_called_once_with("http://127.0.0.1:8765/chat#key=abc")


class LanPinDoctorCacheConnectTests(unittest.TestCase):
    def test_invitation_details_parses_tls_spki_and_hf_spec(self):
        from ygaraty.backends.native.qwen4_contributor import invitation_details

        key = "k" * 40
        url, k, spki, hf = invitation_details(
            f"https://192.168.2.119:18876/qwen4#family=qwen4&key={key}"
            "&tls-spki=abc123%3D&hf=unsloth%2FQwen4-35B-A3B-GGUF%3AIQ2_S"
        )
        self.assertEqual(url, "https://192.168.2.119:18876")
        self.assertEqual(k, key)
        self.assertEqual(spki, "abc123=")
        self.assertEqual(hf, "unsloth/Qwen4-35B-A3B-GGUF:IQ2_S")

    def test_join_uses_hf_from_invitation_when_model_omitted(self):
        top = argparse.ArgumentParser()
        subs = top.add_subparsers(dest="command")
        contributors.add_parser(subs)
        key = "a" * 40
        url = (
            f"https://192.168.2.119:18876/qwen4#family=qwen4&key={key}"
            "&hf=unsloth%2FQwen4-35B-A3B-GGUF%3AIQ2_S"
        )
        args = top.parse_args(["join", url])
        cmd = contributors.command(args)
        self.assertIn("--gguf", cmd)
        self.assertIn("unsloth/Qwen4-35B-A3B-GGUF:IQ2_S", cmd)

    def test_doctor_and_connect_snippets(self):
        from ygaraty.backends.webgpu import diagnostics

        with patch.object(diagnostics, "_system_ram_gib", return_value=16):
            report = diagnostics.collect_doctor_report()
        self.assertEqual(report["recommended_model"], "bienenelfe-mini")
        self.assertIn(report["recommended_backend"], ("metal", "vulkan", "webgpu"))
        self.assertIn(report["recommended_quant"], ("IQ2_S", "Q4_K_M"))

        snip = diagnostics.format_connect_snippets(
            "http://127.0.0.1:8765/v1", model="qwen4", api_key="local", client="all"
        )
        self.assertIn("http://127.0.0.1:8765/v1/chat/completions", snip)
        self.assertIn("OpenAI(", snip)
        self.assertIn("Cursor", snip)

    def test_model_cache_ls_and_rm(self):
        from ygaraty.backends.webgpu import models_cache

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hf_dir = root / "yg_hf" / "unsloth--Qwen4-35B-A3B-GGUF"
            hf_dir.mkdir(parents=True)
            (hf_dir / "Qwen4-35B-A3B-IQ2_S.gguf").write_bytes(b"123456")
            (hf_dir / "mtp-Qwen4-35B-A3B-Q4_0.gguf").write_bytes(b"mtp")
            with patch.dict(
                os.environ,
                {"YGARATY_HF_CACHE_DIR": str(root / "yg_hf"), "HF_HOME": str(root / "empty_hf")},
            ):
                rows = models_cache.list_cached_models()
                matched = [r for r in rows if r["name"] == "unsloth/Qwen4-35B-A3B-GGUF"]
                self.assertEqual(len(matched), 1)
                self.assertEqual(matched[0]["quants"], ["IQ2_S"])
                self.assertIn("MTP", matched[0]["sidecars"])

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = models_cache.run_rm(argparse.Namespace(target="unsloth/Qwen4-35B-A3B-GGUF"))
                self.assertEqual(rc, 0)
                self.assertFalse(hf_dir.exists())


if __name__ == "__main__":
    unittest.main()
