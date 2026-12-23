"""Cache inspection, placement and monitoring must never start or stop a worker."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.webgpu import (
    cli,
    daemon,
    dashboard,
    remote_peer,
    remotes,
    selection,
    split_run,
)

GIB = 1 << 30


class SelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(
            patch.dict(
                os.environ,
                HOME=temp.name,
                HF_HOME=temp.name,
                YGARATY_HF_CACHE_DIR=temp.name,
                YGARATY_SESSIONS_FILE=str(self.root / "sessions"),
            )
        )
        self.enterContext(
            patch.object(
                remotes,
                "profiles",
                return_value={
                    "one": dict(destination="first"),
                    "two": dict(destination="second"),
                },
            )
        )
        self.enterContext(
            patch.object(
                daemon, "start_background", side_effect=AssertionError
            )
        )
        self.enterContext(
            patch.object(daemon, "_stop_entry", side_effect=AssertionError)
        )

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(list(args)), 0)
        return output.getvalue()

    def test_partial_download_and_projector(self):
        spec = dict(name="test", repo="org/test", quant="Q4_K_M", size=100)
        folder = self.root / "org--test"
        folder.mkdir()
        (folder / "test-Q4_K_M-00001-of-00002.gguf").write_bytes(bytes(60))
        second = folder / "test-Q4_K_M-00002-of-00002.gguf"
        part = folder / (second.name + ".part")
        part.write_bytes(bytes(10))
        (folder / ("._" + second.name)).write_bytes(bytes(4096))
        (folder / "._mmproj-F16.gguf").write_bytes(bytes(4096))
        files = remote_peer.model_files([spec])["test"]
        self.assertEqual(files["remaining_bytes"], 30)
        self.assertEqual(files["missing_shards"], [second.name])
        self.assertFalse(files["projector"])
        self.assertFalse(files["quants"])
        part.rename(second)
        second.write_bytes(bytes(40))
        (folder / "mmproj-BF16.gguf").write_bytes(b"GGUF")
        files = remote_peer.model_files([spec])["test"]
        self.assertEqual(files["quants"], ["Q4_K_M"])
        self.assertTrue(files["projector"])
        self.assertEqual(files["remaining_bytes"], 0)

    @staticmethod
    def report(name, specs):
        files = {
            s["name"]: dict(
                quants=[s["quant"]] if s["name"] == "s5-nano" else [],
                missing_shards=[],
                projector=False,
                remaining_bytes=0 if s["name"] == "s5-nano" else s["size"],
            )
            for s in specs
        }
        return dict(
            model_files=files,
            backend="metal",
            available_gib=4,
            gpu_gib=8,
            native=True,
        )

    def test_fit_and_cached_filters(self):
        with patch.object(
            selection, "inspect_worker", side_effect=self.report
        ):
            rows = json.loads(self.invoke("models", "--fits", "one", "--json"))
            self.assertEqual(
                [r["model"] for r in rows],
                ["s5-nano", "qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b"],
            )
            self.assertIn("projector missing", rows[1]["workers"][0]["vision"])
            rows = json.loads(
                self.invoke("models", "list", "--available", "--json")
            )
            self.assertEqual([r["model"] for r in rows], ["s5-nano"])
            self.assertEqual(rows[0]["workers"][0]["worker"], "local")

    def test_split_compare_without_startup(self):
        def probe(name, specs):
            report = self.report(name, specs)
            report["model_files"]["qwen3.8-27b"]["remaining_bytes"] = 0
            return report

        header = dict(
            config=dict(layers=64, hidden=64),
            path="/private/model.gguf",
            tensors={
                f"blk.{i}.w": dict(offset=64 + i * (1 << 20), nbytes=1 << 20)
                for i in range(64)
            },
        )
        with (
            patch.object(selection, "inspect_worker", side_effect=probe),
            patch.object(split_run, "query", return_value=header) as query,
        ):
            output = self.invoke(
                "models",
                "info",
                "qwen3.8-27b",
                "--remote",
                "one",
                "--remote",
                "two",
                "--json",
            )
        self.assertTrue(query.call_args.args[2]["preview"])
        self.assertNotIn("/private/", output)
        result = json.loads(output)
        self.assertEqual(len(result["split"]["stages"]), 2)
        self.assertIn("Split", result["recommendation"])

    def test_offline_worker_does_not_hide_online_estimate(self):
        def probe(name, specs):
            if name == "two":
                raise ValueError("two offline")
            return self.report(name, specs)

        with patch.object(selection, "inspect_worker", side_effect=probe):
            output = self.invoke(
                "models",
                "info",
                "qwen4",
                "--context",
                "8192",
                "--slots",
                "2",
                "--remote",
                "one",
                "--remote",
                "two",
            )
        self.assertIn("two offline", output)
        self.assertIn("14.16 GiB", output)
        self.assertIn("Prior validation", output)

    def test_watch_json_and_sanitized_telemetry(self):
        row = dict(
            status="online",
            available_ram_gib=1,
            total_ram_gib=16,
            jobs=1,
            offline_cache="SSD",
            latency_ms=6,
            runtime_matches=False,
            chat_matches=False,
        )
        with (
            patch.object(remotes, "worker_inventory", return_value=row),
            patch.object(
                dashboard.time, "sleep", side_effect=[None, KeyboardInterrupt]
            ),
        ):
            lines = self.invoke(
                "remote", "list", "--watch", "--json"
            ).splitlines()
        self.assertEqual(len(lines), 2)
        data = json.loads(lines[1])["one"]
        self.assertIn("SSD offline", data["warnings"])
        self.assertIn(
            "possible orphan or another coordinator", data["warnings"]
        )
        self.assertEqual(data["memory_pressure"], "high")
        self.assertNotIn(
            "secret",
            str(dashboard.telemetry(dict(key="secret", volume="\nsecret"))),
        )

    def test_live_stage_assignment(self):
        entry = dict(
            id="test",
            pid=42,
            state="ready",
            remote="one,two",
            port=9000,
            model="demo",
            restart="secret",
            workspace="/private",
        )
        stages = [
            dict(layers=[0, 5], allocated_bytes=GIB),
            dict(layers=[5, 10], gpu_peak_bytes=2 * GIB),
        ]
        with (
            patch.object(
                daemon, "load_sessions", return_value={"test": entry}
            ) as load,
            patch.object(daemon, "_is_alive", return_value=True),
            patch.object(dashboard, "workers", return_value=stages),
        ):
            data = dashboard.assignments({"one", "two"})
        load.assert_called_once_with(prune=False)
        self.assertEqual(data["two"][0]["stage"], "B")
        self.assertEqual(data["two"][0]["gpu_peak_bytes"], 2 * GIB)
        self.assertNotIn("secret", str(data))

    def test_watch_offline_rejected(self):
        with (
            patch.object(remotes, "ssh", side_effect=AssertionError),
            self.assertRaises(SystemExit),
            redirect_stderr(io.StringIO()),
        ):
            cli.main(["remote", "list", "--offline", "--watch"])

    def test_chat_overlay_is_temporary_and_allowlisted(self):
        root = Path(remote_peer.__file__).parent
        payload = remote_peer.chat_payload(root)
        with tempfile.TemporaryDirectory() as folder:
            browser = remote_peer.stage_chat(root, folder, payload)
            self.assertEqual(
                remote_peer.fingerprints(browser.parent)["chat_hash"],
                remote_peer.fingerprints(root)["chat_hash"],
            )
        self.assertFalse(browser.exists())
        with self.assertRaises(ValueError):
            remote_peer.stage_chat(
                root, self.root, dict(payload, **{"../outside": "anything"})
            )
