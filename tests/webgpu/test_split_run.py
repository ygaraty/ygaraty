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

    def test_live_requires_explicit_split_dry_run(self):
        with patch.object(remotes, "probe", side_effect=AssertionError):
            for args in (
                self.command + ["--live"],
                self.command[:-2] + ["--live", "--dry-run"],
            ):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    with self.assertRaises(SystemExit):
                        cli.main(args)
                self.assertIn("--live requires", err.getvalue())

    def test_live_preview_reports_remaining_bytes_without_writes(self):
        header = dict(
            config=dict(layers=64, hidden=64),
            path="/private/model.gguf",
            tensors={
                f"blk.{i}.w": dict(offset=64 + i * (1 << 20), nbytes=1 << 20)
                for i in range(64)
            },
        )
        report = dict(
            native=True,
            backend="metal",
            gpu_gib=24,
            free_bytes=100 << 30,
            cached=[],
        )

        def query(profile, action, job):
            self.assertTrue(job["preview"])
            if action == "describe":
                return header
            if action == "preflight":
                return dict(
                    path=None, space=[100 << 20, 1 << 30], chunks=["one", "bad"]
                )
            self.assertEqual(action, "chunks")
            return ["one", "two"]

        with (
            patch.object(remotes, "probe", return_value=report),
            patch.object(split_run, "query", side_effect=query),
            patch.object(
                daemon, "start_background", side_effect=AssertionError
            ),
            patch.object(
                split_run.socket, "socket", side_effect=AssertionError
            ),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(
                cli.main(
                    self.command
                    + ["--dry-run", "--live", "--json", "--splits", "0,32,64"]
                ),
                0,
            )
        data = json.loads(out.getvalue())
        self.assertNotIn("/private", out.getvalue())
        first, second = data["stages"]
        self.assertEqual(first["transfer_bytes"], 0)
        self.assertEqual(second["layers"], [32, 64])
        self.assertEqual(second["cache"], "partial")
        self.assertEqual(second["transfer_bytes"], (24 << 20) + 64)
        self.assertEqual(
            second["headroom_bytes"] + second["required_bytes"],
            second["usable_bytes"],
        )

    def test_missing_source_preview_never_downloads(self):
        with patch.object(split_peer, "find_model", return_value=None) as find:
            self.assertIsNone(split_peer.describe(dict(preview=True)))
        self.assertFalse(find.call_args.kwargs["download"])

    def test_live_preview_checks_all_caches_before_suggesting_pull(self):
        args = self.args("--dry-run", "--live")
        model = split_run.validate(args)
        with (
            patch.object(
                split_run, "probe_workers", return_value=([{}, {}], [1, 1])
            ),
            patch.object(split_run, "query", return_value=None) as query,
            self.assertRaisesRegex(ValueError, "ygaraty pull"),
        ):
            split_run.live_preview(args, ["a", "b"], model, {})
        self.assertEqual(
            [call.args[:2] for call in query.call_args_list],
            [("a", "describe"), ("b", "describe")],
        )

    def test_inkling_split_keeps_loop_and_counts_fp16_visits(self):
        self.command[1] = "inkling-2-mini"
        model = split_run.validate(self.args("--generate", "1024"))
        self.assertEqual(model["bounds"], [0, 18, 24])
        self.assertEqual(model["tokens"], 1024)
        with self.assertRaisesRegex(ValueError, "loop"):
            split_run.validate(self.args("--splits", "0,12,24"))
        header = dict(
            config=dict(
                family="inkling2",
                layers=24,
                head_dim=64,
                kv_heads=2,
                passes=3,
                loop_start=6,
                loop_end=18,
            ),
            tensors={
                "token_embd.weight": dict(offset=64, nbytes=16),
                "token_embd_norm.weight": dict(offset=80, nbytes=4),
                "output_res_query.weight": dict(offset=84, nbytes=8),
                "output.weight": dict(offset=92, nbytes=20),
            },
        )
        profile = split_run.resident_profile(header, model)
        self.assertEqual(profile.embed_bytes, 20)
        self.assertEqual(profile.head_bytes, 28)
        self.assertEqual(
            profile.layers[6].kv_per_slot_bytes, 3 * 2048 * 64 * 2 * 4
        )
        self.assertEqual(
            profile.layers[18].kv_per_slot_bytes, 2048 * 64 * 2 * 4
        )
        self.assertEqual(
            split_run.ranges(header, 18, 24, 112), [(0, 64), (84, 8), (92, 20)]
        )
        self.assertEqual(
            split_run.placement(header, model, [2**30] * 2), [0, 18, 24]
        )
        with self.assertRaisesRegex(split_run.PlacementError, "Inkling"):
            split_run.placement(header, model, [1, 2**30])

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

    def test_source_checks_cache_volume_and_specific_quant(self):
        model = split_run.validate(self.args())
        full = dict(
            name=model["repo"],
            quants=[model["quant"]],
            size_bytes=2 * model["size"],
            quant_bytes={model["quant"]: 1},
        )
        small = dict(
            free_bytes=100 << 30,
            cached=[full],
            shared_disk=False,
            cache_free_bytes=1 << 30,
        )
        other = dict(
            free_bytes=1 << 30,
            cached=[],
            shared_disk=False,
            cache_free_bytes=25 << 30,
        )
        self.assertEqual(split_run.source_index([small, other], model), 1)
        with self.assertRaisesRegex(ValueError, "No worker"):
            split_run.source_index([small], model)
        full["quant_bytes"][model["quant"]] = model["size"]
        self.assertEqual(split_run.source_index([small, other], model), 0)

    def test_linux_apu_credits_half_uncounted_reclaim_with_existing_caps(self):
        report = dict(
            system="Linux",
            backend="vulkan",
            gpu_gib=3,
            shared_gib=15,
            shared_free_gib=14,
            available_ram_gib=16,
            gpu_reclaim_gib=9,
            gpu_reclaim_extra_gib=8,
        )
        self.assertEqual(split_run.budget(report, None), 7 << 30)
        self.assertEqual(split_run.budget(report, 5), 5 << 30)
        report["shared_free_gib"] = 10
        self.assertEqual(split_run.budget(report, None), 6 << 30)
        del report["gpu_reclaim_extra_gib"]
        self.assertEqual(split_run.budget(report, None), int(5.6 * 2**30))

    def test_free_shared_memory_and_host_limit(self):
        report = dict(
            backend="vulkan",
            gpu_gib=3,
            shared_gib=16,
            shared_free_gib=12,
            available_ram_gib=24,
        )
        self.assertEqual(split_run.budget(report, None), int(7.2 * 2**30))
        self.assertEqual(split_run.budget(report, 5), 5 << 30)
        report["available_ram_gib"] = 4
        self.assertEqual(split_run.budget(report, None), int(1.4 * 2**30))
        report["shared_free_gib"] = 0
        with self.assertRaisesRegex(ValueError, "No GPU memory"):
            split_run.budget(report, None)
        del report["shared_free_gib"]
        self.assertEqual(split_run.budget(report, None), 4 << 30)

    def test_restart_rechecks_transient_pressure_only_once(self):
        job = dict(budgets=[1 << 30] * 2, restarting=True, profiles=["a", "b"])
        report = dict(gpu_gib=12, backend="metal")
        with (
            patch.object(split_run.time, "sleep"),
            patch.object(remotes, "probe", return_value=report) as probe,
            patch.object(
                split_run,
                "placement",
                side_effect=[
                    split_run.PlacementError("busy"),
                    [0, 17, 48],
                ],
            ) as plan,
        ):
            self.assertEqual(
                split_run.resolve_bounds({}, {}, job, 8), [0, 17, 48]
            )
            self.assertEqual(plan.call_args.args[2], [8 << 30] * 2)
            self.assertEqual(probe.call_count, 2)
            plan.side_effect = split_run.PlacementError("still busy")
            with self.assertRaisesRegex(ValueError, "still busy"):
                split_run.resolve_bounds({}, {}, job, 8)
            self.assertEqual(probe.call_count, 4)

    def test_stage_space_checked_before_transfer(self):
        check = dict(path=None, space=[2 << 30, 1 << 30])
        with patch.object(split_run, "query", return_value=check):
            with self.assertRaisesRegex(ValueError, "second needs 2.00 GiB"):
                split_run.preflight({}, "second", {}, {})
            check["space"][1] = 3 << 30
            self.assertIsNone(split_run.preflight({}, "second", {}, {}))

    def test_fit_and_manual_budget(self):
        header = {
            "config": {"layers": 8, "hidden": 64},
            "tensors": {f"blk.{i}.w": {"nbytes": 256 << 20} for i in range(8)},
        }
        model = dict(layers=8, context=128, bounds=None)
        bounds = split_run.placement(header, model, [1 << 30, 4 << 30])
        previous = [[0, 5], [5, 8]]
        self.assertEqual(
            split_run.placement(header, model, [4 << 30] * 2, previous),
            [0, 5, 8],
        )
        self.assertEqual(
            split_run.placement(header, model, [1 << 30, 4 << 30], previous),
            bounds,
        )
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

    def test_error_suggests_only_feasible_boundaries_or_context(self):
        header = dict(
            config=dict(layers=4, hidden=64),
            tensors={f"blk.{i}.w": dict(nbytes=256 << 20) for i in range(4)},
        )
        model = dict(
            layers=4, context=512, bounds=[0, 3, 4], workers=["first", "second"]
        )
        with self.assertRaisesRegex(
            split_run.PlacementError, "first layers .* usable.*--splits 0,2,4"
        ):
            split_run.placement(header, model, [1 << 30] * 2)
        model.update(context=32768, bounds=None, tokens=32768)
        with self.assertRaisesRegex(
            split_run.PlacementError, "--context"
        ) as caught:
            split_run.placement(header, model, [1 << 30] * 2)
        words = str(caught.exception).split()
        smaller = int(words[words.index("--context") + 1])
        self.assertLess(smaller, model["context"])
        split_run.placement(header, dict(model, context=smaller), [1 << 30] * 2)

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
            patch.object(split_run, "query", return_value=dict(path=str(path))),
            patch.object(split_run, "peer", side_effect=AssertionError),
        ):
            self.assertEqual(
                split_run.preflight({}, "worker", job, {}), str(path)
            )

    def test_interrupted_sparse_transfer_checks_chunks_before_resuming(self):
        job = dict(
            model="example", pins=["a"], size=20, ranges=[(0, 3), (6, 12)]
        )
        src = self.root / "source.gguf"
        src.write_bytes(b"abc---defghijklmnop--")
        payload = b"abcdefghijklmno"
        partial = split_peer.partial_path(job)
        with (
            patch.object(split_peer, "CHUNK", 4),
            patch.object(split_run, "CHUNK", 4),
        ):
            with self.assertRaises(ConnectionError):
                split_peer.receive_stage(job, io.BytesIO(payload[:10]))
            self.assertFalse(split_peer.stage_path(job).exists())
            with partial.open("r+b") as out:
                out.seek(9)
                out.write(b"!")
            saved = split_peer.chunk_hashes(partial, job["ranges"])
            self.assertEqual(len(saved), 2)
            expected = split_peer.chunk_hashes(src, job["ranges"], len(saved))
            check = dict(path=None, chunks=saved, space=[100, 96])
            with patch.object(
                split_run, "query", side_effect=[check, expected]
            ):
                split_run.preflight({}, "worker", job, {})
            self.assertEqual(job["skip"], 4)
            buf = io.BytesIO()
            with patch.object(
                split_peer.sys, "stdout", SimpleNamespace(buffer=buf)
            ):
                split_peer.send_stage(src, job["ranges"], job["skip"])
            self.assertEqual(buf.getvalue()[:-32], payload[4:])
            buf.seek(0)
            path = Path(split_peer.receive_stage(job, buf))
            self.assertFalse(partial.exists())
            self.assertEqual(
                path.read_bytes(), b"abc" + bytes(3) + payload[3:] + bytes(2)
            )

    def test_transfer_retries_are_bounded_and_recheck_cache(self):
        with (
            patch.object(
                split_run, "distribute", side_effect=BrokenPipeError
            ) as send,
            patch.object(split_run, "preflight", return_value=None) as check,
            patch.object(split_run.time, "sleep"),
        ):
            with self.assertRaisesRegex(ValueError, "restart"):
                split_run.transfer_stage({}, {}, "worker", {}, Mock())
            self.assertEqual(send.call_count, 4)
            self.assertEqual(check.call_count, 3)
            check.return_value = "already-finished.gguf"
            self.assertEqual(
                split_run.transfer_stage({}, {}, "worker", {}, Mock()),
                "already-finished.gguf",
            )

    def test_smaller_stage_reuses_only_verified_ranges(self):
        job = dict(model="example", pins=["a"], size=6, ranges=[(0, 2), (4, 1)])
        folder = split_peer.stage_path(job).parent
        folder.mkdir(parents=True)
        path = folder / "larger.gguf"
        path.write_bytes(b"abcdef")
        match = split_peer.candidate(job)
        self.assertEqual(match["digest"], hashlib.sha256(b"abe").hexdigest())
        check = dict(path=None, space=[100, 0], candidate=match)
        with patch.object(
            split_run, "query", side_effect=[check, match["digest"]]
        ):
            self.assertEqual(
                split_run.preflight({}, "first", job, {}), str(path)
            )
        with patch.object(split_run, "query", side_effect=[check, "different"]):
            with self.assertRaisesRegex(ValueError, "first needs"):
                split_run.preflight({}, "first", job, {})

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
        self.exercise_supervisor()

    def test_ssh_loss_during_generation_rejoins_only_failed_worker(self):
        self.exercise_supervisor(disconnect=True)

    def exercise_supervisor(self, disconnect=False):
        args = self.args()
        model = split_run.validate(args)
        model["bounds"] = [0, 14, 64]
        keys = self.root / "keys"
        keys.mkdir()
        (keys / "owner.key").write_text("private")
        (keys / "contributor.url").write_text("http://localhost/#key=example")
        progress = split_run.Progress(args, self.root)
        coordinator = Mock()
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
        expected = [("a", "one"), ("b", "two")]
        if disconnect:
            reports[-1]["active_chats"] = 1
            reports.extend(
                [
                    dict(state="unavailable", workers=[ready, waiting]),
                    dict(state="unavailable", workers=[ready, waiting]),
                    dict(reports[-1], active_chats=0),
                ]
            )
            workers[1].poll.side_effect = [None, 255]
            workers[1].returncode = 255
            workers.append(Mock())
            workers[-1].poll.return_value = None
            expected.append(("b", "two"))
        coordinator.poll.side_effect = [None] * len(reports) + [1, 1]
        now = 0

        def advance(seconds):
            nonlocal now
            now += seconds

        with (
            patch.object(split_run.time, "monotonic", lambda: now),
            patch.object(progress, "publish") as publish,
            patch.object(
                split_run.subprocess, "Popen", return_value=coordinator
            ),
            patch.object(split_run, "join", side_effect=workers) as join,
            patch.object(split_run, "fetch_status", side_effect=reports),
            patch.object(split_run.time, "sleep", side_effect=advance),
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
            expected,
        )
        if disconnect:
            phases = [call.args[0] for call in publish.call_args_list]
            self.assertIn("reconnecting", phases)
            self.assertEqual(phases.count("ready"), 2)
        for worker in workers:
            worker.stdin.close.assert_called_once()
            if worker.returncode != 255:
                worker.wait.assert_called_once()
