"""Offline regression checks for the CLI workflows published in the guides."""

import contextlib
import io
import json
import os
import re
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ygaraty.backends.webgpu import catalog, cli, daemon, remotes, models_cache
from ygaraty.backends.webgpu.checkpoints import source


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = patch.dict(os.environ, XDG_CONFIG_HOME=temp.name, HOME=temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.parser = cli.build_parser()[0]

    def test_documented_commands(self):
        docs = Path(__file__).resolve().parents[2] / "docs"
        count = 0
        for guide in (
            "ssh",
            "daily-use",
            "commands",
            "inference",
            "quickstart",
            "training",
        ):
            text = (docs / (guide + ".md")).read_text().replace("\\\n", " ")
            for block in re.findall(
                r"^\x60{3}(?:sh|bash|zsh|console)\n(.*?)^\x60{3}",
                text,
                re.M | re.S,
            ):
                for line in block.splitlines():
                    if not line.startswith("ygaraty "):
                        continue
                    with self.subTest(guide=guide, line=line):
                        argv = shlex.split(line.split("|")[0], comments=True)[
                            1:
                        ]
                        if argv[0] == "update":
                            from ygaraty import update

                            update.build_parser().parse_args(argv[1:])
                        elif argv[0] == "train":
                            from ygaraty.training import (
                                __main__ as train_main,
                                launch as train_launch,
                                native_cli,
                            )

                            rest = argv[1:]
                            dist, forwarded = train_main._extract_distribution(
                                rest
                            )
                            if dist == "diloco":
                                native_cli.build_diloco_parser().parse_args(
                                    forwarded
                                )
                            elif dist == "pipeline":
                                native_cli.build_pipeline_parser().parse_args(
                                    forwarded
                                )
                            elif rest and rest[0] == "serve":
                                train_launch.build_parser().parse_args(
                                    rest[1:]
                                )
                            elif rest and rest[0] == "contribute":
                                native_cli.build_contribute_parser().parse_args(
                                    rest[1:]
                                )
                            elif rest and rest[0] == "plan":
                                native_cli.build_plan_parser().parse_args(
                                    rest[1:]
                                )
                            elif rest and rest[0] == "diloco":
                                native_cli.build_diloco_parser().parse_args(
                                    rest[1:]
                                )
                            elif rest and rest[0] == "pipeline":
                                native_cli.build_pipeline_parser().parse_args(
                                    rest[1:]
                                )
                            else:
                                train_main.build_parser().parse_args(rest)
                        else:
                            self.parser.parse_args(argv)
                        count += 1
        self.assertGreaterEqual(count, 20)

    def test_profiles_and_offline_preview(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            add = self.parser.parse_args(
                "remote add studio ssh-alias -p 2222".split()
            )
            remotes.run(add)
            self.assertEqual(
                remotes.profile_path().stat().st_mode & 0o777, 0o600
            )
            with self.assertRaisesRegex(ValueError, "replace"):
                remotes.run(add)
            self.assertIn(
                "StrictHostKeyChecking=yes",
                remotes.ssh(remotes.lookup("studio")),
            )
            with patch.object(remotes, "probe", side_effect=AssertionError):
                self.assertEqual(
                    cli.main(
                        "run qwen3.5-0.8b --remote studio --dry-run".split()
                    ),
                    0,
                )
            self.assertIn("worker studio", out.getvalue())
            remotes.run(self.parser.parse_args("remote remove studio".split()))
            self.assertFalse(remotes.profiles())
        for dest in ("-oProxyCommand=x", "host;echo", "a@b@c"):
            with self.assertRaises(ValueError):
                remotes.validate(dict(destination=dest))

    def test_named_remote_does_not_plan_weights_on_caller(self):
        report = dict(native=True, free_bytes=500 << 30)
        with (
            patch.object(
                remotes, "lookup", return_value={"destination": "studio"}
            ),
            patch.object(remotes, "probe", return_value=report),
            patch.object(remotes, "describe", return_value="ready"),
            patch.object(remotes.socket, "socket"),
            patch.object(daemon, "load_sessions", return_value={}),
            patch.object(daemon, "start_background", return_value=0) as start,
            patch(
                "ygaraty.backends.webgpu.preview.plan",
                side_effect=AssertionError,
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                cli.main(
                    "run qwen3-coder-30b --remote studio --open-chat".split()
                ),
                0,
            )
            self.assertEqual(
                start.call_args.kwargs["remote_job"]["coordinator"], "remote"
            )
            self.assertEqual(start.call_args.args[1].coordinator, "remote")

    def test_remote_local_inputs_and_explicit_override(self):
        with patch.object(remotes, "lookup", return_value={}):
            for model, extra in [
                ("qwen3-coder-30b", ["--coordinator", "local"]),
                ("qwen3-coder-30b", ["--workspace", str(self.root)]),
                (
                    "qwen3-coder-30b",
                    ["--bundle", str(self.root / "bundle.json")],
                ),
                ("qwen3-coder-30b", ["--checkpoint", str(self.root)]),
                (str(self.root), []),
            ]:
                with (
                    self.subTest(model=model, extra=extra),
                    contextlib.redirect_stdout(io.StringIO()) as out,
                ):
                    self.assertEqual(
                        cli.main(
                            [
                                "run",
                                model,
                                "--remote",
                                "studio",
                                "--dry-run",
                                "--json",
                                *extra,
                            ]
                        ),
                        0,
                    )
                    self.assertEqual(
                        json.loads(out.getvalue())["coordinator"], "local"
                    )

    def test_pid_reuse(self):
        with (
            patch.object(daemon, "_identity", return_value="other"),
            patch.object(daemon, "_terminate_pid") as kill,
        ):
            with self.assertRaises(ValueError):
                daemon._stop_entry(dict(pid=123, identity="original"))
            kill.assert_not_called()

    def test_calculator_and_local_auto(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(
                cli.main("models fit --ram 16 --disk 0.01 --json".split()), 0
            )
        rows = json.loads(out.getvalue())
        self.assertTrue(rows)
        self.assertTrue(all(r["result"] == "low disk" for r in rows))
        for name, size in (("chat-Q4_K_M.gguf", 100), ("chat-Q8_0.gguf", 200)):
            (self.root / name).write_bytes(bytes(size))
        self.assertEqual(
            catalog.auto_quant("qwen3.5-0.8b", 8, folder=self.root), "Q8_0"
        )
        with self.assertRaises(ValueError):
            catalog.auto_quant("qwen3.5-0.8b", 0.1, folder=self.root)

    def test_resume_rejects_wrong_range(self):
        dest = self.root / "file.gguf"
        part = self.root / "file.gguf.part"
        part.write_bytes(b"abc")
        response = io.BytesIO(b"def")
        response.status = 206
        response.headers = {"Content-Range": "bytes 0-2/3"}
        with self.assertRaisesRegex(ValueError, "range"):
            source._download_hf_file(
                "a/b",
                dest.name,
                dest,
                opener=lambda *a, **k: response,
                quiet=True,
            )
        self.assertEqual(part.read_bytes(), b"abc")
        self.assertFalse(dest.exists())

    def test_removal_preview(self):
        folder = self.root / "model"
        folder.mkdir()
        (folder / "test.gguf").write_bytes(b"weights")
        with (
            patch.object(source, "hf_cache_root", return_value=self.root),
            patch.object(
                models_cache,
                "list_cached_models",
                return_value=[
                    dict(name="model", path=str(folder), removable=True)
                ],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            models_cache.run_rm(
                self.parser.parse_args(["rm", "model", "--dry-run"])
            )
        self.assertTrue(folder.is_dir())

    def test_explicit_resume_checks_digest_before_publish(self):
        import hashlib

        target = self.root / "org--repo" / "test.gguf"
        target.parent.mkdir()
        part = target.with_suffix(".gguf.part")
        args = self.parser.parse_args(
            ["cache", "--resume", str(part), "--json"]
        )

        def listing(repo, sizes, digests):
            self.assertEqual(repo, "org/repo")
            sizes[target.name] = 6
            digests[target.name] = hashlib.sha256(b"abcdef").hexdigest()
            return [target.name]

        def download(request, timeout):
            self.assertEqual(request.headers["Range"], "bytes=3-")
            response = io.BytesIO(b"def")
            response.status = 206
            response.headers = {
                "Content-Range": "bytes 3-5/6",
                "Content-Length": "3",
            }
            return response

        with (
            patch.object(source, "hf_cache_root", return_value=self.root),
            patch.object(source, "_list_hf_ggufs", side_effect=listing),
            patch.object(
                source.urllib.request, "urlopen", side_effect=download
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            part.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                models_cache.run_cache(args)
            self.assertFalse(target.exists())
            part.write_bytes(b"abc")
            models_cache.run_cache(args)
            self.assertEqual(target.read_bytes(), b"abcdef")
