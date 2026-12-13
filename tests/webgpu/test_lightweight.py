"""SSH Qwen4 coordinator tests with no GPU, SSH host or model download."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ygaraty.backends.native import qwen4_session as q4
from ygaraty.backends.webgpu import cli, daemon, remote_peer, remotes
from ygaraty.backends.webgpu.checkpoints import qwen4_tokenizer


class LightweightTests(unittest.TestCase):
    def test_placement(self):
        for model, extra, location, lightweight in [
            ("qwen4", [], "local", True),
            ("qwen4-35b-a3b", ["--remote-model", "/models/a.gguf"], "local", True),
            ("qwen4", ["--coordinator", "remote"], "remote", False),
            ("qwen4", ["--checkpoint", "/models"], "local", False),
            ("qwen3.5-0.8b", [], "remote", False),
        ]:
            with (
                self.subTest(model=model, extra=extra),
                patch.object(remotes, "lookup", return_value={}),
                patch.object(remotes, "probe", side_effect=AssertionError),
                redirect_stdout(io.StringIO()) as out,
            ):
                cli.main(["run", model, "--remote", "studio", "--dry-run", "--json", *extra])
                plan = json.loads(out.getvalue())
                self.assertEqual(plan["coordinator"], location)
                self.assertEqual(plan.get("weights") == "worker", lightweight)

    def test_no_local_plan_and_compact_selection(self):
        report = dict(native=True, free_bytes=1 << 30, backend="metal",
                      ram_gib=24, compact_qwen4=["trunk", "table"])
        with (
            patch.object(remotes, "lookup", return_value={"destination": "studio"}),
            patch.object(remotes, "probe", return_value=report),
            patch.object(remotes, "describe", return_value="ready"),
            patch.object(remotes.socket, "socket"),
            patch.object(daemon, "load_sessions", return_value={}),
            patch.object(daemon, "start_background", return_value=0) as start,
            patch("importlib.util.find_spec", return_value=True),
            patch("ygaraty.backends.webgpu.preview.plan", side_effect=AssertionError),
            redirect_stdout(io.StringIO()),
        ):
            cli.main(["run", "qwen4-35b-a3b", "--remote", "studio"])
            job = start.call_args.kwargs["remote_job"]
            self.assertEqual(job["compact"], ["trunk", "table"])
            self.assertEqual(job["coordinator"], "local")

    def test_metadata_roundtrip_and_identity_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fixture.gguf"
            path.write_bytes(b"fixture weights")
            manifest = dict(paths=[str(path)], config=dict(layers=40, context=2048),
                            tensors={"token_embd.weight": {"shape": [248320, 4]}}, ngram={})
            identity = q4.model_identity(manifest)
            header = SimpleNamespace(metadata={
                "tokenizer.ggml.tokens": ["test"], "tokenizer.ggml.pre": "qwen4",
                "general.architecture": "qwen4exp", "private": "omit",
            })
            with (
                patch("ygaraty.backends.native.qwen4_launch._resolve_qwen4_gguf",
                      return_value=(path, None)),
                patch("ygaraty.backends.webgpu.checkpoints.qwen4_gguf.Model") as model,
                patch("ygaraty.backends.webgpu.checkpoints.gguf_remote.read_header", return_value=header),
            ):
                model.return_value.__enter__.return_value.manifest.return_value = manifest
                snapshot = remote_peer.qwen4_metadata({})
            snapshot.pop("checkpoint")
            snapshot.pop("ngram")
            encoded = json.dumps(snapshot)
            for hidden in (root, "omit", "fixture weights"):
                self.assertNotIn(hidden, encoded)

        with (
            patch.object(qwen4_tokenizer, "TextTokenizer") as tokenizer,
            patch.object(q4, "model_identity", side_effect=AssertionError),
        ):
            session = q4.load_session(None, 1, 40, "a"*32, "b"*32, 1,
                                      context=4096, metadata=json.loads(encoded))
            tokenizer.from_gguf.assert_not_called()
            self.assertEqual(session.config["context"], 4096)
            self.assertEqual(session.identity, identity)
            join = dict(slot=0, executor="c-wgpu", identity="wrong")
            with self.assertRaisesRegex(ValueError, "identity"):
                session.join(join)
            self.assertEqual(session.join(dict(join, identity=identity))["last"], 40)
            for corrupt in (dict(version=2), dict(shards=["bad"]),
                            dict(manifest=dict(snapshot["manifest"], paths=["file"]))):
                with self.assertRaisesRegex(ValueError, "metadata"):
                    q4.remote_inputs(snapshot | corrupt)

    def test_invalid_ssh_response(self):
        for response in ("broken", '{"checkpoint":"../unsafe","ngram":null}'):
            command = [sys.executable, "-c", f"input(); print({response!r})"]
            with patch.object(remotes, "ssh", return_value=command):
                with self.assertRaisesRegex(ValueError, "metadata"):
                    remotes.fetch_qwen4_metadata({}, None, None, None)
