"""Launch local contributor processes against a public invitation."""

import argparse
import getpass
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent


def add_parser(commands):
    parser = commands.add_parser(
        "contribute", help="Join a session as a GPU contributor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  ygaraty contribute --runtime native          # paste a session link\n"
                "  ygaraty contribute --runtime native --check  # probe the GPU before joining"),
    )
    parser.add_argument("url", nargs="?", help="Session contributor link from launch (native prompts in a terminal)")
    parser.add_argument(
        "--runtime",
        choices=("headless", "deno", "wgpu", "native", "deno-native", "c", "kyse", "node", "bun"),
        default="headless",
        help="Use native for a browser-free bundle contributor",
    )
    parser.add_argument(
        "--backend", choices=("auto", "specialized", "wgpu", "c-wgpu"),
        help="Native execution: auto selects by assignment; specialized uses the dense 0.8B helper; wgpu uses Deno WebGPU; c-wgpu uses the local native WebGPU C library",
    )
    parser.add_argument("--webrtc-package", type=Path, help="Native Qwen: installed node-datachannel package directory for peer links")
    parser.add_argument("--native-checkpoint", type=Path, help="Beta: local Kyse model.bin/tokenizer.bin directory")
    parser.add_argument("--native-worker", type=Path, help="Beta: path to the Kyse Metal stage executable")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--moe-batch-size", type=int, choices=(1, 2, 4, 8), default=1, help="Qwen4 preview: experts per GPU submission")
    parser.add_argument("--tensor-io", choices=("auto", "async", "sync"), default="auto", help="Qwen4 preview: local tensor reads")
    parser.add_argument("--profile-host", action="store_true", help="Qwen4 preview: print host timing counters")
    parser.add_argument("--qwen4-gguf", type=Path, help="Qwen4 preview: first local GGUF shard")
    parser.add_argument("--dflash", type=Path, help="Qwen4 DFlash2 drafter directory (config.json + model.safetensors)")
    parser.add_argument("--cpu-expert-layer-batch", action="store_true", help="Qwen4 preview: batch GPU operations between CPU expert handoffs")
    parser.add_argument("--cpu-expert-threads", type=int, choices=range(1, 65), metavar="N", help="Qwen4 preview: packed CPU expert threads (default 4)")
    parser.add_argument("--cpu-expert-library", type=Path, help="Qwen4 preview: compute routed experts with a local CPU_REPACK library")
    parser.add_argument("--native-library", type=Path, help="Qwen4 preview: local C/wgpu library")
    parser.add_argument("--slot", type=int, default=0, help="Qwen4 preview: assigned worker slot (0 or 1)")
    parser.add_argument("--expert-cache-mib", type=int, default=1024, help="Qwen4 preview: GPU expert cache MiB")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a native GPU compute probe without joining or downloading",
    )
    parser.add_argument("--webgpu-module", type=Path)
    parser.add_argument("--dawn-option", action="append", default=[])
    return parser


def command(args):
    fragment = parse_qs(urlsplit(args.url or "").fragment)
    qwen4 = fragment.get("family") == ["qwen4"]
    if qwen4:
        from ..native.qwen4_contributor import invitation

        invitation(args.url)
        if (args.runtime != "native" or args.check or args.num_workers != 1
                or args.backend or args.webrtc_package or args.native_worker
                or args.native_checkpoint or args.webgpu_module or args.dawn_option):
            raise ValueError("Qwen4 requires --runtime native, one process, and no other backend options")
        gguf = getattr(args, "qwen4_gguf", None)
        library = getattr(args, "native_library", None)
        if not gguf or not gguf.is_file() or not library or not library.is_file():
            raise ValueError("Qwen4 requires --qwen4-gguf and --native-library local files")
        cpu = getattr(args, "cpu_expert_library", None)
        layer_batch = getattr(args, "cpu_expert_layer_batch", False)
        threads = getattr(args, "cpu_expert_threads", None)
        if threads is not None and not cpu:
            raise ValueError("--cpu-expert-threads requires --cpu-expert-library")
        if layer_batch and not cpu:
            raise ValueError("--cpu-expert-layer-batch requires --cpu-expert-library")
        if cpu and not cpu.is_file():
            raise ValueError("CPU expert library must be a local file")
        dflash = getattr(args, "dflash", None)
        if dflash and not (dflash.is_dir() and (dflash / "config.json").is_file() and (dflash / "model.safetensors").is_file()):
            raise ValueError("--dflash must be a directory containing config.json and model.safetensors")
        return [sys.executable, "-m", "ygaraty.backends.native.qwen4_contributor", args.url,
                "--gguf", str(gguf.resolve()), "--native-library", str(library.resolve()),
                *(["--dflash", str(dflash.resolve())] if dflash else []),
                *(["--cpu-expert-library", str(cpu.resolve())] if cpu else []),
                *(["--cpu-expert-layer-batch"] if layer_batch else []),
                *(["--cpu-expert-threads", str(threads)] if threads is not None else []),
                "--slot", str(args.slot), "--expert-cache-mib", str(args.expert_cache_mib),
                *(["--profile-host"] if getattr(args, "profile_host", False) else []),
                "--tensor-io", getattr(args, "tensor_io", "auto"),
                "--moe-batch-size", str(getattr(args, "moe_batch_size", 1))]
    if (getattr(args, "cpu_expert_threads", None) is not None or getattr(args, "cpu_expert_layer_batch", False) or getattr(args, "cpu_expert_library", None) or getattr(args, "qwen4_gguf", None) or getattr(args, "native_library", None)
            or getattr(args, "profile_host", False) or getattr(args, "tensor_io", "auto") != "auto"
            or getattr(args, "moe_batch_size", 1) != 1):
        raise ValueError("These options require a Qwen4 session invitation")
    if getattr(args, "backend", None) and args.runtime not in ("native", "deno-native"):
        raise ValueError("--backend requires --runtime native")
    if not 1 <= args.num_workers <= 99:
        raise ValueError("--num-workers must be 1–99")
    if not args.check:
        url = urlsplit(args.url or "")
        if (
            url.scheme not in {"http", "https"}
            or not url.netloc
            or url.username
            or url.password
            or not parse_qs(url.fragment).get("key")
        ):
            raise ValueError("Use the contributor link with #key=...")
        if "pool" in parse_qs(url.fragment):
            raise ValueError("Use a session contributor link, not a pool link")
    direct = platform.system() == "Linux" or (platform.system() == "Darwin" and platform.machine() == "arm64")
    if (args.runtime == "native" and direct
            and not args.backend and not args.webrtc_package):
        if args.native_worker or args.native_checkpoint or args.webgpu_module or args.dawn_option:
            raise ValueError("The standalone native agent accepts a session link; use --runtime kyse for Kyse options")
        return [sys.executable, "-m", "ygaraty.backends.native.auto_agent", "--check" if args.check else args.url]
    if args.runtime == "c":
        if args.webrtc_package or args.native_worker or args.native_checkpoint or args.webgpu_module or args.dawn_option:
            raise ValueError("The standalone C agent uses its compiled backend and coordinator relay")
        exe = shutil.which("ygaraty-agent")
        if not exe:
            raise ValueError("Build ygaraty-agent and put it on PATH")
        if args.check:
            return [exe, "--check"]
        image = Path(os.environ.get("YGARATY_AGENT_IMAGE", "")).expanduser()
        if not image.is_file():
            raise ValueError("Set YGARATY_AGENT_IMAGE to the compiled stage image")
        return [exe, "--image", str(image.resolve()), args.url]
    runtime = "deno" if args.runtime == "wgpu" else args.runtime
    if getattr(args, "webrtc_package", None) and runtime not in ("native", "deno-native"):
        raise ValueError("--webrtc-package requires --runtime native")
    if runtime in ("native","deno-native","kyse"):
        from ..native.client import native_command
        return native_command(args)
    if getattr(args, "native_worker", None) or getattr(args, "native_checkpoint", None):
        raise ValueError("Native checkpoint options require --runtime kyse")
    if runtime == "headless":
        if args.check or args.webgpu_module or args.dawn_option:
            raise ValueError(
                "GPU probe and Dawn options require a native runtime"
            )
        return [
            "bash",
            str(ROOT / "contributors/headless.sh"),
            args.url,
            str(args.num_workers),
        ]
    executable = shutil.which(runtime)
    if not executable:
        raise ValueError(f"{runtime} is not installed or not on PATH")
    if runtime == "deno" and (args.webgpu_module or args.dawn_option):
        raise ValueError("Deno uses built-in wgpu, not Dawn options")
    cmd = [executable]
    if runtime == "deno":
        # Only local modules; weights can redirect to the public model host.
        cmd += ["run", "--no-config", "--no-prompt", "--allow-net"]
        # Match the native launcher's explicit LAN certificate trust. Never
        # disable TLS verification or discover a trusted certificate remotely.
        cert = os.environ.get("YGARATY_LAN_CERT") if not args.check else None
        if cert:
            certificate = Path(cert).expanduser().resolve()
            if not certificate.is_file():
                raise ValueError("YGARATY_LAN_CERT must name an existing certificate file")
            cmd += ["--cert", str(certificate)]
    cmd += [str(ROOT / "browser/native_contributor.mjs")]
    cmd += ["--check"] if args.check else [args.url]
    if args.webgpu_module:
        cmd += ["--webgpu-module", str(args.webgpu_module.resolve())]
    for option in args.dawn_option:
        cmd += ["--dawn-option", option]
    return cmd


def run(args):
    if args.runtime in ("native", "deno-native", "c") and not args.check and not args.url and sys.stdin.isatty():
        try:
            args.url = getpass.getpass("Paste the session contributor link (hidden): ").strip()
        except (KeyboardInterrupt, EOFError):
            return 130
    cmd = command(args)
    count = 1 if args.check or args.runtime == "headless" else args.num_workers
    processes = []
    previous = {}

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupted)
        for i in range(count):
            processes.append(subprocess.Popen(cmd, start_new_session=True))
            print(
                f"Contributor {i + 1}: {args.runtime}, "
                f"pid {processes[-1].pid}",
                flush=True,
            )
        while True:
            codes = [process.poll() for process in processes]
            if any(code is not None for code in codes):
                # One exit stops the group, including when its slot was full.
                return next((code for code in codes if code), 0)
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 0
    finally:
        # Keep signal handling stable while stopping process groups, including
        # Chromium children owned by the headless helper.
        for signum in previous:
            signal.signal(signum, signal.SIG_IGN)
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
