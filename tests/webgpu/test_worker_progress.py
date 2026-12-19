"""Download events share SSH with a private handshake or a JSON reply."""

import io
import json
import os
import select
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ygaraty.backends.webgpu import daemon, remotes, split_run


class WorkerProgressTests(unittest.TestCase):
    def test_worker_connect_retries_other_family_and_restores_read_timeout(self):
        import socket
        from ygaraty.backends.webgpu import remote_peer

        scope = {"_download_fd": 42}
        with patch("os.write") as write, \
                patch("ygaraty.backends.webgpu.checkpoints.source.transfer"), \
                patch("ygaraty.backends.webgpu.checkpoints.source._list_hf_ggufs"), \
                patch("ygaraty.backends.webgpu.checkpoints.source._download_hf_file"):
            exec(remote_peer.DOWNLOAD_HOOK, scope)
            addresses = [(family, socket.SOCK_STREAM, 6, "", (ip, 443)) for family, ip in (
                (socket.AF_INET6, "::1"), (socket.AF_INET6, "::2"), (socket.AF_INET, "127.0.0.1")
            )]
            with patch.object(socket, "getaddrinfo", return_value=addresses), patch.object(socket, "socket") as make:
                sock = make.return_value
                sock.connect.side_effect = [TimeoutError(), None]
                scope["_connect_worker"](("example.org", 443), 60)
                self.assertEqual(sock.connect.call_args.args[0], ("127.0.0.1", 443))
                self.assertEqual(sock.settimeout.call_args.args, (60,))
                write.assert_called_once_with(42, b"@retry\n")

    def test_older_worker_filters_appledouble_before_grouping(self):
        from ygaraty.backends.webgpu import remote_peer, checkpoints
        from ygaraty.backends.webgpu.checkpoints import source

        legacy = SimpleNamespace(_group_gguf_paths=lambda paths: list(paths))
        with patch.object(checkpoints, "source", legacy):
            exec(remote_peer.CACHE_HOOK, {})
        paths = [Path("._model.gguf"), Path("model.gguf")]
        self.assertEqual(legacy._group_gguf_paths(paths), paths[1:])
        self.assertIs(checkpoints.source, source)

    def test_partial_frames_and_unknown_size(self):
        data = bytearray(b"@down")
        updates = []
        remotes.consume_downloads(data, updates.append)
        self.assertFalse(updates)
        data.extend(
            b'load 999999 1000000 3.75\n@download 1000000 0 1.00\n{"ok":true}'
        )
        remotes.consume_downloads(data, updates.append)
        self.assertEqual(len(updates), 2)
        self.assertIn("99%", updates[0])
        self.assertIn("3.8 MB/s", updates[0])
        self.assertNotIn("%", updates[1])
        self.assertEqual(json.loads(data), {"ok": True})

    def test_invalid_frame_never_echoes_credentials(self):
        for frame in (
            b"@download private",
            b"@download 11 10 1.00",
            b"@" + b"a" * 100,
        ):
            with self.assertRaises(ValueError) as exc:
                remotes.consume_downloads(bytearray(frame + b"\n"), self.fail)
            self.assertNotIn("private", str(exc.exception))

    def test_qwen4_and_split_replies_keep_json_intact(self):
        script = (
            'input(); print("@metadata"); print("@retry"); print("@connecting"); '
            'print("@download 500000000 2000000000 25.00"); '
            'print(\'{"checkpoint":"/tmp/test","ngram":null}\')'
        )
        with patch.object(
            remotes, "ssh", return_value=[sys.executable, "-c", script]
        ):
            for operation in (
                lambda update: remotes.fetch_qwen4_metadata(
                    {}, None, None, None, update
                ),
                lambda update: split_run.query({}, "describe", {}, update),
            ):
                updates = []
                result = operation(updates.append)
                self.assertEqual(result["checkpoint"], "/tmp/test")
                self.assertEqual(
                    updates, ["checking Hugging Face model files",
                              "connection failed · trying another address",
                              "connecting to download server",
                              "download 25% · 0.50/2.00 GB · 25.0 MB/s"]
                )

    @unittest.skipUnless(
        os.name == "posix", "worker SSH uses POSIX descriptors"
    )
    def test_worker_subprocess_emits_only_transfer_records(self):
        # Exercise the actual child launch and callback with the network replaced.
        fixture = """
import io, tempfile, pathlib
class Sample(io.BytesIO):
    headers = {"Content-Length": "1048576"}
with tempfile.TemporaryDirectory() as root:
    _download_source._download_hf_file(
        "test/repo", "file.gguf", pathlib.Path(root) / "file.gguf",
        opener=lambda *args, **kwargs: Sample(bytes(1048576)))
print("private-child-output", flush=True)
raise SystemExit(0)
"""
        program = """
import sys
from ygaraty.backends.webgpu import remote_peer
remote_peer.DOWNLOAD_HOOK += sys.argv[1]
remote_peer.run(dict(workspace="sample", port=0, args=["run", "sample"]))
"""
        with tempfile.TemporaryDirectory() as home:
            with subprocess.Popen(
                [sys.executable, "-c", program, fixture],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=dict(os.environ, HOME=home),
            ) as child:
                try:
                    self.assertTrue(
                        select.select([child.stdout], [], [], 10)[0]
                    )
                    frame = child.stdout.readline()
                    self.assertIn(
                        "download 100%", remotes.download_label(frame.strip())
                    )
                    output, _ = child.communicate(timeout=5)
                    self.assertEqual(output, b"")
                finally:
                    if child.poll() is None:
                        child.kill()

    def test_progress_before_owner_key(self):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(
                remote="studio",
                port=8765,
                model="test",
                remote_model=None,
                open_chat=False,
                slots=1,
                backend="auto",
                speculative="auto",
                context=None,
                memory_gb=None,
                generate=None,
            )
            job = dict(
                coordinator="remote",
                tag="sample",
                quant=None,
                profile={},
                workspace=root,
                port=23456,
            )
            frames = [
                b"@download 1000000 4000000 1.00\n",
                b"private_test_key_0123456789\n",
            ]
            states = []

            def capture(state, links, phase):
                states.append((phase, state.stages, links))

            with (
                patch.object(remotes, "ssh", return_value=["fake"]),
                patch.object(remotes.subprocess, "Popen") as start,
                patch.object(remotes.signal, "signal"),
                patch.object(
                    remotes.select, "select", return_value=([1], [], [])
                ),
                patch.object(
                    remotes, "fetch_status", return_value={"state": "ready"}
                ),
                patch.object(remotes.time, "sleep"),
                patch.object(daemon, "publish_state", side_effect=capture),
                patch(
                    "ygaraty.backends.webgpu.recovery.requested",
                    return_value=False,
                ),
                redirect_stdout(io.StringIO()) as out,
            ):
                child = start.return_value
                child.stdout.readline.side_effect = frames
                child.poll.side_effect = [None, None, 1]
                child.returncode = 1
                with self.assertRaisesRegex(
                    ValueError, "Remote process exited"
                ):
                    remotes.supervise(args, job)
            self.assertIn("studio · download 25%", out.getvalue())
            self.assertNotIn("private_test_key", out.getvalue())
            self.assertEqual(states[0][0], "preparing")
            self.assertEqual(states[0][2], {})
            self.assertIn("25%", states[0][1][0]["state"])
            self.assertEqual(states[-1][0], "ready")
            self.assertEqual(
                (Path(root) / "keys/owner.key").read_bytes(), frames[1].strip()
            )
