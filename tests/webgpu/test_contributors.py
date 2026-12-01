"""Native runtime selection and process-group lifecycle."""

import argparse
from itertools import product
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ygaraty.backends.webgpu import contributors


def args(*argv):
    parser = argparse.ArgumentParser()
    contributors.add_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(["contribute", *argv])


class ContributorTests(unittest.TestCase):
    def test_native_dispatch_is_opt_in(self):
        with patch("ygaraty.backends.native.client.native_command", return_value=["beta"]) as build:
            options = args("--runtime", "deno-native", "--check")
            self.assertEqual(contributors.command(options), ["beta"])
            build.assert_called_once_with(options)
        with self.assertRaisesRegex(ValueError, "--runtime kyse"):
            contributors.command(args("--runtime", "wgpu", "--check", "--native-worker", "/tmp/stage"))

    @patch("platform.machine", return_value="arm64")
    @patch("platform.system", return_value="Darwin")
    def test_apple_native_resolves_from_link(self, system, machine):
        link = "http://localhost:8000/#key=example"
        command = contributors.command(args("--runtime", "native", link))
        self.assertEqual(command[1:], ["-m", "ygaraty.backends.native.auto_agent", link])

    @patch("platform.system", return_value="Linux")
    def test_linux_native_uses_standalone_launcher_for_probe_and_join(self, system):
        for link in ("--check", "http://localhost:8000/#key=example"):
            with self.subTest(link=link), patch("shutil.which", return_value=None):
                command = contributors.command(args("--runtime", "native", link))
                self.assertEqual(command[1:], ["-m", "ygaraty.backends.native.auto_agent", link])

    @patch("sys.stdin.isatty", return_value=True)
    @patch("getpass.getpass", side_effect=EOFError)
    def test_native_join_cancelled_at_hidden_prompt(self, prompt, tty):
        self.assertEqual(contributors.run(args("--runtime", "native")), 130)
        prompt.assert_called_once()

    @patch("shutil.which", return_value="/bin/deno")
    def test_explicit_wgpu_backend_has_no_helper_permission(self, which):
        cmd = contributors.command(args("--runtime", "native", "--backend", "wgpu", "--check"))
        self.assertNotIn("--bundle-worker", cmd)
        self.assertFalse(any(arg.startswith("--allow-run") for arg in cmd))
        with self.assertRaisesRegex(ValueError, "--backend requires"):
            contributors.command(args("--runtime", "deno", "--backend", "specialized", "--check"))

    @patch("shutil.which", return_value="/bin/deno")
    def test_c_executor_uses_only_selected_library(self, which):
        opts = args("--runtime", "native", "--backend", "c-wgpu", "--check")
        with patch.dict("os.environ", {"YGARATY_C_WGPU_LIBRARY": ""}):
            with self.assertRaisesRegex(ValueError, "YGARATY_C_WGPU_LIBRARY"):
                contributors.command(opts)
        with tempfile.NamedTemporaryFile() as lib:
            path = str(Path(lib.name).resolve())
            with patch.dict("os.environ", {"YGARATY_C_WGPU_LIBRARY": path}):
                cmd = contributors.command(opts)
            self.assertEqual(cmd[cmd.index("--c-stage-library")+1], path)
            self.assertEqual([v for v in cmd if v.startswith("--allow-ffi")], ["--allow-ffi="+path])
            self.assertNotIn("--bundle-worker", cmd)

    @patch("shutil.which", side_effect=lambda name: "/opt/bin/ygaraty-agent" if name == "ygaraty-agent" else None)
    def test_c_agent_has_no_javascript_runtime_dependency(self, which):
        self.assertEqual(contributors.command(args("--runtime", "c", "--check")),
                         ["/opt/bin/ygaraty-agent", "--check"])
        url = "http://localhost:8000/#key=test"
        with tempfile.NamedTemporaryFile() as image, patch.dict("os.environ", {"YGARATY_AGENT_IMAGE": image.name}):
            self.assertEqual(contributors.command(args("--runtime", "c", url)),
                             ["/opt/bin/ygaraty-agent", "--image", str(Path(image.name).resolve()), url])
        with patch.dict("os.environ", {"YGARATY_AGENT_IMAGE": ""}):
            with self.assertRaisesRegex(ValueError, "YGARATY_AGENT_IMAGE"):
                contributors.command(args("--runtime", "c", url))

    @patch("platform.machine", return_value="arm64")
    @patch("platform.system", return_value="Darwin")
    @patch("shutil.which", return_value="/bin/deno")
    def test_independent_packed_kernel_switches(self, which, system, machine):
        options = args("--runtime", "native", "--backend", "wgpu", "http://localhost:8000/#key=test")
        for gate, down, delta, output in product(("on", "off"), repeat=4):
            with self.subTest(gate=gate, down=down, delta=delta, output=output), patch.dict(
                "os.environ", {"YGARATY_Q4_GATE_UP": gate, "YGARATY_Q4_DOWN": down, "YGARATY_Q4_DELTA": delta, "YGARATY_Q4_DELTA_OUT": output}
            ):
                cmd = contributors.command(options)
                for flag, enabled in (("--q4-gate-up", gate), ("--q4-down", down), ("--q4-delta", delta), ("--q4-delta-out", output)):
                    self.assertEqual(flag in cmd, enabled == "on")
                    if enabled == "on":
                        self.assertIn("@compute", cmd[cmd.index(flag) + 1])

    @patch.dict("os.environ", {"YGARATY_NATIVE_WORKER": "/missing/kyse",
                               "YGARATY_NATIVE_CHECKPOINT": "/missing/checkpoint"})
    @patch("platform.system", return_value="Linux")
    @patch("shutil.which", return_value="/bin/deno")
    def test_native_ignores_legacy_environment(self, which, system):
        cmd = contributors.command(args("--runtime", "native", "--check"))
        self.assertIn("ygaraty.backends.native.auto_agent", cmd)
        legacy = contributors.command(args("--runtime", "deno-native", "--check"))
        self.assertIn("--bundle-worker", legacy)
        self.assertNotIn("--kyse", legacy)
        with self.assertRaisesRegex(ValueError, "--runtime kyse"):
            contributors.command(args("--runtime", "native", "--check", "--native-worker", "/missing"))

    @patch("platform.system", return_value="Linux")
    @patch("shutil.which", return_value="/bin/deno")
    def test_webrtc_uses_only_the_selected_native_addon(self, which, system):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp).resolve()
            argv = ["--runtime", "native", "--check", "--webrtc-package", temp]
            with self.assertRaisesRegex(ValueError, "native addon"):
                contributors.command(args(*argv))
            entry = package / "dist/esm/polyfill/index.mjs"
            addon = package / "build/Release/node_datachannel.node"
            for path in (entry, addon):
                path.parent.mkdir(parents=True)
                path.touch()
            cmd = contributors.command(args(*argv))
            self.assertIn(f"--allow-ffi={addon}", cmd)
            self.assertIn(f"--allow-read={package}", cmd)
            self.assertEqual(cmd[cmd.index("--webrtc-module") + 1], str(entry))
            self.assertNotIn("--allow-ffi", cmd)
            with self.assertRaisesRegex(ValueError, "requires --runtime native"):
                contributors.command(args("--runtime", "headless", "--webrtc-package", temp, "--check"))

    @patch("shutil.which", side_effect=lambda value: "/bin/" + value)
    def test_runtime_commands_and_validation(self, which):
        for runtime in ("deno", "wgpu", "node", "bun"):
            cmd = contributors.command(args("--runtime", runtime, "--check"))
            self.assertTrue(
                cmd[0].endswith(
                    "/deno" if runtime == "wgpu" else "/" + runtime
                )
            )
            self.assertEqual(cmd[-1], "--check")
            if runtime in {"deno", "wgpu"}:
                self.assertIn("--allow-net", cmd)
                self.assertNotIn("-A", cmd)
        for extra in (["--num-workers", "0"], [], ["file:///x#key=a"]):
            with self.assertRaises(ValueError):
                contributors.command(args(*extra))
        with self.assertRaises(ValueError):
            contributors.command(
                args(
                    "--runtime",
                    "deno",
                    "--check",
                    "--dawn-option",
                    "backend=metal",
                )
            )
        cmd = contributors.command(
            args("https://example.test/#key=a", "--num-workers", "2")
        )
        self.assertEqual(cmd[-1], "2")
        self.assertTrue(Path(cmd[1]).is_file())

    @patch("shutil.which", return_value="/bin/node")
    @patch("signal.signal")
    @patch("os.killpg")
    @patch("subprocess.Popen")
    def test_failed_worker_stops_other_workers(self, popen, kill, sig, which):
        first = Mock(pid=111)
        first.poll.return_value = 1
        second = Mock(pid=222)
        second.poll.return_value = None
        popen.side_effect = [first, second]
        result = contributors.run(
            args(
                "https://example.test/#key=a",
                "--runtime",
                "node",
                "--num-workers",
                "2",
            )
        )
        self.assertEqual(result, 1)
        self.assertEqual(popen.call_count, 2)
        kill.assert_called_once_with(222, signal.SIGTERM)
        second.wait.assert_called_once_with(timeout=5)

    @patch("shutil.which", return_value="/bin/node")
    @patch("signal.signal")
    @patch("subprocess.Popen")
    def test_observed_failure_takes_precedence_over_completed_sibling(self, popen, sig, which):
        workers = [Mock(), Mock()]
        workers[0].poll.return_value = 0
        workers[1].poll.return_value = 2
        popen.side_effect = workers
        result = contributors.run(args("https://example.test/#key=a", "--runtime", "node", "--num-workers", "2"))
        self.assertEqual(result, 2)

    @patch("shutil.which", return_value="/bin/node")
    @patch("signal.signal")
    @patch("os.killpg")
    @patch("subprocess.Popen")
    def test_partial_spawn_failure_stops_started_worker(
        self, popen, kill, sig, which
    ):
        first = Mock(pid=111)
        first.poll.return_value = None
        popen.side_effect = [first, OSError("spawn failed")]
        with self.assertRaises(OSError):
            contributors.run(
                args(
                    "https://example.test/#key=a",
                    "--runtime",
                    "node",
                    "--num-workers",
                    "2",
                )
            )
        kill.assert_called_once_with(111, signal.SIGTERM)
