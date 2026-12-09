import subprocess
import unittest

from ygaraty.backends.webgpu.daemon import build_background_command


class BackgroundEntrypointTest(unittest.TestCase):
    def test_detached_launch_invokes_cli(self):
        command = build_background_command(["launch", "--bg", "--help"])
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--num-workers", result.stdout)
