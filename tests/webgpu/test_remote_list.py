"""Worker inventory stays usable when a peer cannot be reached."""

import io
import json
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.webgpu import cli, remote_peer, remotes


class RemoteListTests(unittest.TestCase):
    profiles = {
        "first": dict(destination="first", port=2222),
        "second": dict(destination="second"),
        "third": dict(destination="third"),
    }

    def listing(self, *args):
        with (
            patch.object(remotes, "profiles", return_value=self.profiles),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(cli.main(["remote", "list", *args]), 0)
        return out.getvalue()

    def test_offline_preserves_original_json_and_skips_ssh(self):
        with patch.object(remotes, "ssh", side_effect=AssertionError):
            self.assertEqual(
                json.loads(self.listing("--offline", "--json")), self.profiles
            )
            self.assertIn("SSH config", self.listing("--offline"))

    def test_mixed_status_and_json(self):
        def probe(command, **kwargs):
            self.assertEqual(json.loads(kwargs["input"]), {"inventory": True})
            if command[-2] == "second":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            if command[-2] == "third":
                return subprocess.CompletedProcess(
                    command, 255, "", "Permission denied"
                )
            data = dict(
                processor="Apple M5",
                available_ram_gib=6.75,
                available_vram_gib=None,
                unified_memory=True,
            )
            return subprocess.CompletedProcess(command, 0, json.dumps(data), "")

        with patch.object(remotes.subprocess, "run", side_effect=probe):
            table = self.listing()
            rows = json.loads(self.listing("--json"))
        for text in (
            "online",
            "offline",
            "error",
            "first:2222",
            "6.8 GiB",
            "unified",
            "Apple M5",
        ):
            self.assertIn(text, table)
        self.assertEqual(rows["first"]["available_ram_gib"], 6.75)
        self.assertIsNone(rows["first"]["available_vram_gib"])
        self.assertEqual(rows["second"]["status"], "offline")
        self.assertEqual(rows["third"]["status"], "error")

    def test_gpu_reclaim_excludes_memory_already_available(self):
        zones = "Node 0, zone Normal\n low 10\n high 20\n protection: (0, 5)\n"
        mem = {
            "MemFree": 1140,
            "Active(file)": 500,
            "Inactive(file)": 500,
            "MemAvailable": 2000,
            "MemTotal": 4000,
            "GPUReclaim": 1000,
        }
        self.assertEqual(remote_peer.uncounted_gpu_kib(mem, zones, 4), 1000)
        self.assertEqual(remote_peer.uncounted_gpu_kib(mem, "", 4), 0)
        mem["MemAvailable"] = 2400
        self.assertEqual(remote_peer.uncounted_gpu_kib(mem, zones, 4), 600)
        mem["MemAvailable"] = 3000
        self.assertEqual(remote_peer.uncounted_gpu_kib(mem, zones, 4), 0)

    def test_linux_separate_ram_and_vram(self):
        files = {
            "cpuinfo": "model name : AMD Ryzen",
            "meminfo": "MemAvailable: 8388608 kB\nGPUReclaim: 2097152 kB",
            "zoneinfo": "",
            "mem_info_vram_total": str(4 << 30),
            "mem_info_vram_used": str(1 << 30),
        }
        device = Path("/sys/class/drm/card0/device/mem_info_vram_total")
        with (
            patch("platform.system", return_value="Linux"),
            patch.object(Path, "glob", return_value=[device]),
            patch.object(Path, "is_file", lambda p: p.name in files),
            patch.object(Path, "exists", lambda p: p.name in files),
            patch.object(Path, "read_text", lambda p: files[p.name]),
        ):
            info = remote_peer.inventory()
        self.assertEqual(info["processor"], "AMD Ryzen")
        self.assertEqual(info["available_ram_gib"], 8)
        self.assertEqual(info["available_vram_gib"], 3)
        self.assertEqual(info["gpu_reclaim_gib"], 2)
        self.assertFalse(info["unified_memory"])
