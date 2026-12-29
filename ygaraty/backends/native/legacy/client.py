"""Resolve local resources for the opt-in Apple Metal contributor."""
import hashlib
import os
import platform
import shutil
import sys
from pathlib import Path


def native_command(args):
    if args.runtime in ("native", "deno-native"):
        if args.native_worker or args.native_checkpoint:
            raise ValueError("Kyse checkpoint and helper flags require --runtime kyse")
        if platform.system() not in ("Darwin","Linux") or (platform.system()=="Darwin" and platform.machine()!="arm64"):
            raise ValueError("Native Qwen requires Apple Silicon or Linux")
        if args.webgpu_module or args.dawn_option:
            raise ValueError("Dawn options do not apply to native Qwen")
        deno = shutil.which("deno")
        if not deno:
            raise ValueError("Deno is required for contributor admission")
        wrapper = Path(__file__).with_name("contributor_worker.sh").resolve()
        script = wrapper.parents[1] / "webgpu/browser/native_contributor.mjs"
        cert = os.getenv("YGARATY_LAN_CERT")
        tls = ["--cert",str(Path(cert).resolve())] if cert else []
        permissions, transport = [], []
        if getattr(args, "webrtc_package", None):
            package = args.webrtc_package.resolve()
            entry = package / "dist/esm/polyfill/index.mjs"
            addon = package / "build/Release/node_datachannel.node"
            if not entry.is_file() or not addon.is_file():
                raise ValueError("Expected an installed node-datachannel package with its native addon")
            permissions = [f"--allow-read={package}", f"--allow-ffi={addon}"]
            transport = ["--webrtc-module", str(entry)]
        backend = getattr(args, "backend", None) or "auto"
        helper = ["--bundle-worker", str(wrapper), sys.executable] if backend in ("auto", "specialized") else []
        if backend == "c-wgpu":
            library = Path(os.environ.get("YGARATY_C_WGPU_LIBRARY", "")).expanduser().resolve()
            if not library.is_file():
                raise ValueError("Set YGARATY_C_WGPU_LIBRARY to the native C stage library")
            ffi = [str(library)]
            if getattr(args, "webrtc_package", None):
                permissions.remove(f"--allow-ffi={addon}")
                ffi.append(str(addon))
            permissions.append("--allow-ffi=" + ",".join(ffi))
            transport.extend(["--c-stage-library", str(library)])
        shaders = []
        if (platform.system() == "Darwin" and backend != "specialized" and not args.check):
            from ygaraty.compiler.packed_matvec import render_q4_0_delta, render_q4_0_down, render_q4_0_gate_up, render_q4_0_residual
            if os.getenv("YGARATY_Q4_GATE_UP", "on") != "off":
                shaders.extend(["--q4-gate-up", render_q4_0_gate_up()])
            if os.getenv("YGARATY_Q4_DELTA", "on") != "off":
                shaders.extend(["--q4-delta", render_q4_0_delta()])
            if os.getenv("YGARATY_Q4_DELTA_OUT", "on") != "off":
                shaders.extend(["--q4-delta-out", render_q4_0_residual(4096)])
            if os.getenv("YGARATY_Q4_DOWN", "on") != "off":
                shaders.extend(["--q4-down", render_q4_0_down()])
        if helper:
            permissions.append(f"--allow-run={wrapper}")
        return [deno, "run", "--no-config", "--no-prompt", "--allow-net", *tls,
                *permissions, str(script), *transport, "--backend", backend, *helper, *shaders,
                "--check" if args.check else args.url]
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Native beta requires Apple Silicon macOS")
    if args.webgpu_module or args.dawn_option:
        raise ValueError("Dawn options do not apply to the native beta")
    deno = shutil.which("deno")
    worker = args.native_worker or os.getenv("YGARATY_NATIVE_WORKER") or shutil.which("ygaraty-kyse-stage")
    checkpoint = args.native_checkpoint or os.getenv("YGARATY_NATIVE_CHECKPOINT")
    if not deno or not worker or not checkpoint:
        raise ValueError("Native beta requires Deno, --native-worker and --native-checkpoint (see docs/contributing-gpu.md)")
    worker = Path(worker).resolve()
    root = Path(checkpoint).resolve()
    if not worker.is_file() or not os.access(worker, os.X_OK):
        raise ValueError("Native stage helper is missing or not executable")
    hashes = []
    for name in ("model.bin", "tokenizer.bin"):
        path = root / name
        if not path.is_file():
            raise ValueError(f"Native checkpoint is missing {name}")
        with path.open("rb") as f:
            hashes.append(hashlib.file_digest(f, "sha256").hexdigest())
    script = Path(__file__).resolve().parents[1] / "webgpu/browser/native_contributor.mjs"
    return [deno, "run", "--no-config", "--no-prompt", "--allow-net",
            f"--allow-run={worker}", str(script), "--kyse", str(worker),
            str(root/"model.bin"), str(root/"tokenizer.bin"), *hashes,
            str((root/"model.bin").stat().st_size),
            "--check" if args.check else args.url]
