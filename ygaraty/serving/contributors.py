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

from ygaraty.backends.webgpu import browser_assets

ROOT = Path(browser_assets.__file__).resolve().parent


def add_parser(commands):
    parser = commands.add_parser(
        "contribute",
        aliases=("join",),
        help="Join a session as a GPU contributor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  ygaraty join https://host:8765/qwen4#... --model ./my-hf-folder/\n"
                "  ygaraty contribute --runtime native          # paste a session link\n"
                "  ygaraty contribute --runtime native --check  # probe the GPU before joining"),
    )
    parser.add_argument("url", nargs="?", help="Session contributor link from launch (native prompts in a terminal)")
    parser.add_argument(
        "--runtime",
        choices=("headless", "deno", "wgpu", "native", "deno-native", "c", "kyse", "node", "bun"),
        default=None,
        help="Worker runtime (default: native for Qwen4 invitations, headless otherwise)",
    )
    parser.add_argument(
        "--backend", choices=("auto", "metal", "vulkan", "webgpu", "specialized", "wgpu", "c-wgpu"),
        help="Compute backend: auto selects Native Metal (macOS) or Native Vulkan (Linux), falling back to WebGPU",
    )
    parser.add_argument("--model", "--qwen4-gguf", dest="model", help="Local .gguf, local HF folder, or HF repo (org/repo[:QUANT])")
    parser.add_argument("--quant", help="Quantization selector for HF repos or multi-quant folders (e.g. IQ2_S)")
    parser.add_argument("--drafter", "--dflash", dest="dflash", type=Path, help="Optional speculative drafter directory (DFlash2 config.json + model.safetensors)")
    parser.add_argument("--slot", type=int, default=0, help="Assigned worker slot (0 or 1)")
    parser.add_argument("--native-library", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--webrtc-package", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--native-checkpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--native-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--num-workers", type=int, default=1, help="Number of local worker processes")
    parser.add_argument("--moe-batch-size", type=int, choices=(1, 2, 4, 8), default=1, help=argparse.SUPPRESS)
    parser.add_argument("--tensor-io", choices=("auto", "async", "sync"), default="auto", help=argparse.SUPPRESS)
    parser.add_argument("--profile-host", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cpu-expert-layer-batch", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cpu-expert-threads", type=int, choices=range(1, 65), metavar="N", help=argparse.SUPPRESS)
    parser.add_argument("--cpu-expert-library", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--expert-cache-mib", type=int, default=1024, help=argparse.SUPPRESS)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a native GPU compute probe without joining or downloading",
    )
    parser.add_argument("--webgpu-module", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--dawn-option", action="append", default=[], help=argparse.SUPPRESS)
    return parser


def command(args):
    fragment = parse_qs(urlsplit(args.url or "").fragment)
    qwen4 = fragment.get("family") == ["qwen4"]
    runtime_val = args.runtime if args.runtime is not None else ("native" if qwen4 else "headless")
    args.runtime = runtime_val
    if qwen4:
        from ygaraty.backends.native.qwen4_contributor import invitation

        invitation(args.url)
        backend = getattr(args, "backend", None) or "auto"
        if (runtime_val != "native" or args.check or args.num_workers != 1
                or backend not in ("auto", "metal", "vulkan", "webgpu", "c-wgpu")
                or args.webrtc_package or args.native_worker
                or args.native_checkpoint or args.webgpu_module or args.dawn_option):
            raise ValueError("Qwen4 requires --runtime native, one process, and --backend auto|metal|vulkan|webgpu")
        model_arg = getattr(args, "model", None) or getattr(args, "qwen4_gguf", None)
        if not model_arg:
            hf_vals = fragment.get("hf") or []
            model_arg = hf_vals[0] if hf_vals else None
        if not model_arg:
            raise ValueError("Qwen4 requires --model (local .gguf, local HF folder, or org/repo[:QUANT])")
        model_str = str(model_arg)
        library = getattr(args, "native_library", None)
        if library is not None and not library.is_file():
            raise ValueError("--native-library must name an existing local file")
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
            raise ValueError("--drafter/--dflash must be a directory containing config.json and model.safetensors")
        quant = getattr(args, "quant", None)
        return [sys.executable, "-m", "ygaraty.backends.native.qwen4_contributor", args.url,
                "--gguf", model_str,
                "--backend", backend,
                *(["--quant", quant] if quant else []),
                *(["--native-library", str(library.resolve())] if library else []),
                *(["--dflash", str(dflash.resolve())] if dflash else []),
                *(["--cpu-expert-library", str(cpu.resolve())] if cpu else []),
                *(["--cpu-expert-layer-batch"] if layer_batch else []),
                *(["--cpu-expert-threads", str(threads)] if threads is not None else []),
                "--slot", str(args.slot), "--expert-cache-mib", str(args.expert_cache_mib),
                *(["--profile-host"] if getattr(args, "profile_host", False) else []),
                "--tensor-io", getattr(args, "tensor_io", "auto"),
                "--moe-batch-size", str(getattr(args, "moe_batch_size", 1))]
    if (getattr(args, "cpu_expert_threads", None) is not None or getattr(args, "cpu_expert_layer_batch", False) or getattr(args, "cpu_expert_library", None) or getattr(args, "model", None) or getattr(args, "qwen4_gguf", None) or getattr(args, "native_library", None)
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
        from ygaraty.backends.native.client import native_command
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
