"""Ordered SSH placement and transfer protocol, without sockets or GPUs."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ygaraty.backends.webgpu import (
    cli,
    completion,
    daemon,
    remotes,
    split_peer,
    split_run,
    status_command,
)


class SplitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(
            os.environ,
            HOME=temp.name,
            XDG_CONFIG_HOME=temp.name,
            YGARATY_SESSIONS_FILE=str(self.root / "sessions.json"),
        )
        env.start()
        self.addCleanup(env.stop)
        self.command = "run qwen3.8-27b --remote first --remote second".split()
        with contextlib.redirect_stdout(io.StringIO()):
            for name in ("first", "second"):
                self.assertEqual(cli.main(["remote", "add", name, name]), 0)

    def args(self, *extra):
        a = cli.build_parser()[0].parse_args(self.command + list(extra))
        a.model = a.model_pos
        return a

    def test_preview_offline_and_completion(self):
        with (
            patch.object(remotes, "probe", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(
                cli.main(self.command + ["--dry-run", "--json"]), 0
            )
        data = json.loads(out.getvalue())
        self.assertEqual(data["coordinator"], "local")
        self.assertEqual(data["workers"], ["first", "second"])
        self.assertEqual(data["wire"], "f32")
        self.assertEqual(
            completion.candidates(
                ["", "run", "qwen3.8-27b", "--remote", "first", "--remote"]
            ),
            ["second"],
        )

    def test_reject_invalid_placements_before_ssh(self):
        for extra in (
            ["--coordinator", "remote"],
            ["--remote", "first"],
            ["--splits", "0,64"],
            ["--splits", "0,64,64"],
            ["--lan"],
            ["--no-auth"],
            ["--slots", "2"],
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                split_run.validate(self.args(*extra))
        self.assertEqual(
            split_run.validate(self.args("--splits", "0,14,64"))["bounds"],
            [0, 14, 64],
        )

    def test_launch_uses_cached_source_and_single_supervisor(self):
        report = dict(
            native=True,
            backend="metal",
            gpu_gib=24,
            free_bytes=100 << 30,
            cached=[],
        )
        source = dict(
            report,
            free_bytes=1 << 30,
            cached=[
                dict(
                    name="Qwen3.8-27B-GGUF",
                    size_bytes=17 << 30,
                    quants=["Q4_K_M"],
                )
            ],
        )
        with (
            patch.object(remotes, "probe", side_effect=[report, source]),
            patch.object(remotes, "describe", return_value="test"),
            patch.object(split_run.socket, "socket"),
            patch.object(daemon, "start_background", return_value=0) as start,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(cli.main(self.command), 0)
        start.assert_called_once()
        job = start.call_args.kwargs["remote_job"]
        self.assertEqual(job["source"], 1)
        self.assertEqual(
            [p["destination"] for p in job["profiles"]], ["first", "second"]
        )

    def test_fit_and_manual_budget(self):
        header = {
            "config": {"layers": 8, "hidden": 64},
            "tensors": {f"blk.{i}.w": {"nbytes": 256 << 20} for i in range(8)},
        }
        model = dict(layers=8, context=128, bounds=None)
        bounds = split_run.placement(header, model, [1 << 30, 4 << 30])
        self.assertLess(bounds[1], 4)
        self.assertEqual(bounds[::2], [0, 8])
        with self.assertRaisesRegex(ValueError, "GPU budget"):
            split_run.placement(
                header, dict(model, bounds=[0, 5, 8]), [1 << 30, 4 << 30]
            )
        self.assertLess(
            split_run.budget(
                dict(gpu_gib=24, available_gib=4, backend="metal"), None
            ),
            5 << 30,
        )

    def test_resident_experts_are_required_by_native_split(self):
        header = dict(
            config=dict(layers=4, hidden=64, experts=8, top_k=1),
            tensors={
                f"blk.{i}.ffn_up_exps.weight": {"nbytes": 512 << 20}
                for i in range(4)
            },
        )
        model = dict(layers=4, context=128, bounds=None)
        with self.assertRaisesRegex(ValueError, "No layer split"):
            split_run.placement(header, model, [1 << 30, 1 << 30])
        self.assertEqual(
            split_run.placement(header, model, [1 << 30, 3 << 30]), [0, 1, 4]
        )

    def test_sparse_transfer_and_reuse(self):
        tensors = {
            key: dict(offset=i + 1, nbytes=1)
            for i, key in enumerate(
                ["token_embd.weight", "blk.0.w", "blk.1.w", "output.weight"]
            )
        }
        header = dict(config=dict(layers=2), tensors=tensors)
        first = split_run.ranges(header, 0, 1, 5)
        last = split_run.ranges(header, 1, 2, 5)
        self.assertEqual(first, [(0, 1), (1, 1), (2, 1)])
        self.assertEqual(last, [(0, 1), (3, 1), (4, 1)])
        src = self.root / "file.gguf"
        src.write_bytes(b"abcde")
        buf = io.BytesIO()
        with patch.object(
            split_peer.sys, "stdout", SimpleNamespace(buffer=buf)
        ):
            split_peer.send_stage(src, last)
        self.assertEqual(
            buf.getvalue(), b"ade" + hashlib.sha256(b"ade").digest()
        )
        job = dict(size=5, model="example", pins=["a"], ranges=last)
        with self.assertRaisesRegex(ValueError, "checksum"):
            split_peer.receive_stage(job, io.BytesIO(b"bad" + bytes(32)))
        self.assertFalse(split_peer.stage_path(job).exists())
        buf.seek(0)
        path = Path(split_peer.receive_stage(job, buf))
        self.assertEqual(path.read_bytes(), b"a\0\0de")
        self.assertNotEqual(split_peer.stage_path(dict(job, pins=["b"])), path)
        with (
            patch.object(split_run, "query", return_value=str(path)),
            patch.object(split_run, "peer", side_effect=AssertionError),
        ):
            self.assertEqual(
                split_run.distribute({}, {}, job, Mock()), str(path)
            )

    def test_early_status_has_per_worker_progress(self):
        args = self.args()
        state = self.root / "state.json"
        with (
            patch.dict(os.environ, YGARATY_BACKGROUND_STATE=str(state)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            progress = split_run.Progress(args, self.root)
            progress.update(0, "transferring 35%")
        row = daemon.current_session(
            dict(state_file=str(state), id="session", port=8765)
        )
        self.assertFalse(row["api_url"])
        with (
            patch.object(
                daemon, "load_sessions", return_value={"session": row}
            ),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(
                cli.main(["status", "session", "--json"]),
                status_command.NOT_READY,
            )
        self.assertEqual(
            json.loads(out.getvalue())["stages"][0]["state"],
            "transferring 35%",
        )

    def test_order_and_cleanup_on_coordinator_loss(self):
        args = self.args()
        model = split_run.validate(args)
        model["bounds"] = [0, 14, 64]
        keys = self.root / "keys"
        keys.mkdir()
        (keys / "owner.key").write_text("private")
        (keys / "contributor.url").write_text("http://localhost/#key=example")
        progress = split_run.Progress(args, self.root)
        coordinator = Mock()
        coordinator.poll.side_effect = [None] * 4 + [1, 1]
        workers = [Mock(), Mock()]
        for proc in workers:
            proc.poll.return_value = None
        waiting = dict(state="waiting")
        ready = dict(state="ready", layers=[0, 14])
        reports = [
            dict(state="unavailable", workers=[waiting, waiting]),
            dict(
                state="unavailable",
                workers=[dict(ready, state="joining"), waiting],
            ),
            dict(state="unavailable", workers=[ready, waiting]),
            dict(
                state="ready",
                workers=[ready, dict(state="ready", layers=[14, 64])],
            ),
        ]
        with (
            patch.object(
                split_run.subprocess, "Popen", return_value=coordinator
            ),
            patch.object(split_run, "join", side_effect=workers) as join,
            patch.object(split_run, "fetch_status", side_effect=reports),
            patch.object(split_run.time, "sleep"),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "exited"),
        ):
            split_run.host(
                args,
                model,
                self.root,
                ["a", "b"],
                ["one", "two"],
                progress,
                "bundle",
            )
        self.assertEqual(
            [call.args[:2] for call in join.call_args_list],
            [("a", "one"), ("b", "two")],
        )
        for worker in workers:
            worker.stdin.close.assert_called_once()
            worker.wait.assert_called_once()
