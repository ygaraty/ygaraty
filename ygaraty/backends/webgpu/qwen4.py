"""Experimental text-only Qwen4 Q4_K_M native WebGPU commands.

The experimental serve command runs native contributors and supports streamed
and buffered OpenAI-compatible text chat.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse


def parser():
    p = argparse.ArgumentParser(
        prog="ygaraty qwen4",
        description=__doc__,
    )
    commands = p.add_subparsers(dest="command", required=True)
    from ..native.qwen4_session import add_parser

    add_parser(commands)
    run = commands.add_parser("run", help="Generate text with one or two GPUs")
    worker = commands.add_parser(
        "worker", help="Serve the final layers for one conversation over HTTPS"
    )
    for sub in (run, worker):
        sub.add_argument(
            "--moe-batch-size",
            type=int,
            choices=(1, 2, 4, 8),
            default=1,
            help="Selected experts per GPU submission",
        )
        sub.add_argument(
            "--tensor-io",
            choices=("auto", "async", "sync"),
            default="auto",
            help="Local tensor reads; auto uses sync with C/wgpu",
        )
        sub.add_argument(
            "--gguf",
            type=Path,
            required=True,
            help="First local GGUF shard; all shards must be beside it",
        )
        sub.add_argument(
            "--deno", default="deno", help="Deno 2 WebGPU executable"
        )
        sub.add_argument(
            "--native-library",
            type=Path,
            help="Local C/wgpu library; retains TypeScript model scheduling",
        )
        sub.add_argument(
            "--expert-cache-mib",
            type=int,
            default=0,
            help="Local GPU expert LRU budget in MiB; 0 disables it",
        )
        sub.add_argument(
            "--profile-token",
            type=int,
            help="Zero-based position for intrusive GPU timestamp profiling",
        )
        sub.add_argument(
            "--kernels",
            choices=("reference", "fast-q8"),
            default="reference",
            help="Qwen4 packed matrix kernel selection",
        )
    run.add_argument("--num-workers", type=int, choices=(1, 2), required=True)
    run.add_argument("--prompt", required=True)
    run.add_argument(
        "--response-format",
        choices=("token", "logits"),
        default="token",
        help="Two-worker return payload; logits is the comparison/debug mode",
    )
    run.add_argument(
        "--verify-logits",
        action="store_true",
        help="Two workers: record SHA-256 of full logits for each step",
    )
    run.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="1–64; total context at most 2048 tokens",
    )
    run.add_argument(
        "--split",
        type=int,
        default=20,
        help="Two workers: number of initial layers executed locally",
    )
    run.add_argument("--worker-url", help="Final worker's HTTPS /step URL")
    run.add_argument("--ca", type=Path, help="Trusted worker certificate")
    run.add_argument(
        "--auth-file", type=Path, help="Shared private authentication key file"
    )
    run.add_argument(
        "--report", type=Path, help="Save timing and generated-token JSON"
    )
    worker.add_argument("--first-layer", type=int, default=20)
    worker.add_argument("--bind", required=True)
    worker.add_argument("--port", type=int, default=18874)
    worker.add_argument("--cert", type=Path, required=True)
    worker.add_argument("--key", type=Path, required=True)
    worker.add_argument("--auth-file", type=Path, required=True)
    return p


def validate(args, manifest):
    if args.native_library:
        if not args.native_library.is_file():
            raise ValueError("Missing local C/wgpu library")
        if args.profile_token is not None:
            raise ValueError(
                "--profile-token is not supported with --native-library"
            )
    if not 0 <= args.expert_cache_mib <= 65536:
        raise ValueError(
            "--expert-cache-mib must be 0–65536; "
            "choose a budget that fits this GPU"
        )
    if (
        args.profile_token is not None
        and not 0 <= args.profile_token < manifest["config"]["context"]
    ):
        raise ValueError("--profile-token must be within context capacity")
    layers = manifest["config"]["layers"]
    if args.command == "worker":
        if not 0 < args.first_layer < layers or not 1 <= args.port <= 65535:
            raise ValueError("Invalid layer boundary or port")
        for path in (args.cert, args.key, args.auth_file):
            if not path.is_file():
                raise ValueError(f"Missing worker credential file: {path}")
    else:
        if not 1 <= args.max_tokens <= 64:
            raise ValueError("--max-tokens must be 1–64")
        if args.report and args.report.exists():
            raise ValueError("Report already exists; choose a new path")
        if args.num_workers == 1:
            if args.worker_url or args.ca or args.auth_file:
                raise ValueError(
                    "Remote worker options require --num-workers 2"
                )
        else:
            url = urlparse(args.worker_url or "")
            if (
                url.scheme != "https"
                or not url.hostname
                or url.path != "/step"
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "--worker-url must be an HTTPS /step URL "
                    "without credentials or query"
                )
            if not 0 < args.split < layers:
                raise ValueError(
                    "--split must be inside the model layer range"
                )
            if (
                not args.ca
                or not args.ca.is_file()
                or not args.auth_file
                or not args.auth_file.is_file()
            ):
                raise ValueError("Two workers require --ca and --auth-file")
    if args.auth_file and len(args.auth_file.read_text().strip()) < 32:
        raise ValueError(
            "Authentication key must contain at least 32 characters"
        )


def execute(args):
    if args.command == "serve":
        from ..native.qwen4_session import serve

        return serve(args)
    started = time.perf_counter()
    from .checkpoints.qwen4_gguf import Model

    deno = shutil.which(args.deno)
    if not deno:
        raise ValueError(
            "Deno 2 is required for experimental native WebGPU execution"
        )
    with Model(args.gguf) as model:
        manifest = model.manifest()
    validate(args, manifest)
    scripts = Path(__file__).parent / "browser"
    print(
        "Experimental Qwen4: text only, no MTP, one conversation; "
        "PLE stays on CPU/disk.",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory(prefix="ygaraty-qwen4-") as temporary:
        root = Path(temporary)
        manifest_file = root / "manifest.json"
        manifest_file.write_text(json.dumps(manifest))
        command = [
            deno,
            "run",
            "--unstable-webgpu",
            "--allow-read",
            f"--allow-write={root}",
        ]
        if args.native_library:
            command.append(f"--allow-ffi={args.native_library.resolve()}")
        if args.command == "worker":
            config = {
                "nativeLibrary": str(args.native_library.resolve())
                if args.native_library
                else None,
                "tensorIO": args.tensor_io,
                "moeBatchSize": args.moe_batch_size,
                "expertCacheBytes": args.expert_cache_mib * 2**20,
                "profileToken": args.profile_token,
                "kernels": args.kernels,
                "manifest": str(manifest_file),
                "first": args.first_layer,
                "last": manifest["config"]["layers"],
                "keyFile": str(args.auth_file.resolve()),
                "server": {
                    "host": args.bind,
                    "port": args.port,
                    "cert": str(args.cert.resolve()),
                    "key": str(args.key.resolve()),
                },
            }
            config_file = root / "worker.json"
            config_file.write_text(json.dumps(config))
            subprocess.run(
                [
                    *command,
                    f"--allow-net={args.bind}:{args.port}",
                    str(scripts / "qwen4_lan.ts"),
                    str(config_file),
                ],
                check=True,
            )
            return 0
        from .checkpoints.qwen4_tokenizer import TextTokenizer

        tokenizer = TextTokenizer.from_gguf(args.gguf)
        ids = tokenizer.chat([{"role": "user", "content": args.prompt}])
        if len(ids) + args.max_tokens - 1 > manifest["config"]["context"]:
            raise ValueError(
                "Prompt plus generation exceeds the QSA context budget"
            )
        ids_file, output = root / "ids.json", root / "logits.f32"
        ids_file.write_text(json.dumps(ids))
        if args.num_workers == 1:
            command += [
                str(scripts / "qwen4_probe.ts"),
                str(manifest_file),
                str(ids_file),
                str(output),
                "0",
                str(manifest["config"]["layers"]),
                "--kernels",
                args.kernels,
                "--tensor-io",
                args.tensor_io,
                "--moe-batch-size",
                str(args.moe_batch_size),
                "--generate",
                str(args.max_tokens),
                "--expert-cache-mib",
                str(args.expert_cache_mib),
            ]
            if args.native_library:
                command += [
                    "--native-library",
                    str(args.native_library.resolve()),
                ]
            if args.profile_token is not None:
                command += ["--profile-token", str(args.profile_token)]
        else:
            config = {
                "nativeLibrary": str(args.native_library.resolve())
                if args.native_library
                else None,
                "tensorIO": args.tensor_io,
                "moeBatchSize": args.moe_batch_size,
                "expertCacheBytes": args.expert_cache_mib * 2**20,
                "profileToken": args.profile_token,
                "kernels": args.kernels,
                "manifest": str(manifest_file),
                "first": 0,
                "last": args.split,
                "keyFile": str(args.auth_file.resolve()),
                "client": {
                    "url": args.worker_url,
                    "ids": str(ids_file),
                    "output": str(output),
                    "generate": args.max_tokens,
                    "responseFormat": args.response_format,
                    "verifyLogits": args.verify_logits,
                },
            }
            config_file = root / "client.json"
            config_file.write_text(json.dumps(config))
            url = urlparse(args.worker_url)
            host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
            command += [
                f"--allow-net={host}:{url.port or 443}",
                f"--cert={args.ca.resolve()}",
                str(scripts / "qwen4_lan.ts"),
                str(config_file),
            ]
        subprocess.run(command, stdout=sys.stderr, check=True, timeout=1800)
        report = json.loads(output.with_suffix(".f32.json").read_text())
        generated = report["generated"]
        if generated and generated[-1] in (248044, 248046):
            generated = generated[:-1]
        text = tokenizer.decode(generated)
        report["completionSeconds"] = time.perf_counter() - started
        if args.report:
            with args.report.open("x") as handle:
                json.dump({**report, "text": text}, handle, indent=2)
                handle.write("\n")
        print(text)
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return execute(args)
    except (
        ValueError,
        OSError,
        ImportError,
        subprocess.SubprocessError,
    ) as error:
        print(f"ygaraty qwen4: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
