"""Hardware diagnostics (doctor), local benchmarking (bench), and client snippets (connect)."""

from __future__ import annotations

import ctypes
import json
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from ..native import native_build
from . import daemon


def _system_ram_gib() -> float | None:
    sysname = platform.system()
    if sysname == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL).strip()
            return int(out) / (1024**3)
        except Exception:
            return None
    if sysname == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024**2)
        except Exception:
            return None
    return None


def _available_ram_gib():
    """Approximate reclaimable system memory, independent of GPU limits."""
    try:
        if platform.system() == "Linux":
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 2**20, 1)
        elif platform.system() == "Darwin":
            text = subprocess.check_output(
                ["vm_stat"], text=True, stderr=subprocess.DEVNULL
            )
            size = int(text.split("page size of ")[1].split()[0])
            pages = sum(
                int(line.split(":")[1].strip().rstrip("."))
                for line in text.splitlines()
                if line.startswith(("Pages free:", "Pages inactive:"))
            )
            return round(pages * size / 2**30, 1)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return None


def _deno_version() -> str | None:
    exe = shutil.which("deno")
    if not exe:
        return None
    try:
        out = subprocess.check_output([exe, "--version"], text=True, timeout=5)
        return out.splitlines()[0].strip() if out else "deno"
    except Exception:
        return "deno"


def _has_libvulkan() -> bool:
    if platform.system() != "Linux":
        return False
    for p in (
        "/usr/lib/libvulkan.so.1",
        "/usr/lib64/libvulkan.so.1",
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
    ):
        if Path(p).exists():
            return True
    try:
        ctypes.CDLL("libvulkan.so.1")
        return True
    except OSError:
        return False


def collect_doctor_report() -> dict:
    sysname = platform.system()
    arch = platform.machine()
    ram_gib = _system_ram_gib()
    deno = _deno_version()
    backend = native_build.detect_backend("auto")
    metal_ok = native_build._has_metal_toolchain()
    vulkan_ok = native_build._has_vulkan_toolchain() and _has_libvulkan()
    cache_root = native_build.default_cache_root()
    cached_libs = (
        sorted(p.name for p in cache_root.iterdir() if p.is_dir())
        if cache_root.is_dir()
        else []
    )
    from .catalog import catalog, recommendations

    best = recommendations(catalog(), ram_gib)
    return dict(
        os=sysname,
        arch=arch,
        python=platform.python_version(),
        available_ram_gib=_available_ram_gib(),
        ram_gib=round(ram_gib, 1) if ram_gib is not None else None,
        deno=deno,
        metal_toolchain=metal_ok,
        vulkan_toolchain=vulkan_ok,
        recommended_backend=backend,
        recommended_model=best["model"] if best else None,
        recommended_quant=best["hf_quant"] if best else None,
        recommended_workers=1 if best else None,
        native_cache=str(cache_root),
        cached_stages=cached_libs,
    )


def remote_doctor(name, as_json):
    from . import remotes

    report = remotes.probe(remotes.lookup(name))
    issues = []
    for command in ("run", "join"):
        try:
            remotes.check_runtime(report, command)
        except ValueError as error:
            issues.append(f"{error} Try ygaraty remote update {name} --dry-run.")
    if not report["native"] and not report.get("deno"):
        issues.append("Check native GPU drivers and build tools on the remote host.")
    if report["free_bytes"] < 128 << 20:
        issues.append("Free space on the remote cache volume before starting a model.")
    if as_json:
        print(json.dumps(dict(report, remote=name, issues=issues), indent=2))
    else:
        print(f"Ygaraty Doctor · {name}")
        print(f"  System   {report.get('system') or '?'} ({report.get('arch') or '?'})")
        print(f"  Runtime  {report['version']} · Python {report['python']}")
        print(f"  Native   {report['backend']} · {'ready' if report['native'] else 'unavailable'}")
        print(f"  Deno     {report.get('deno') or 'not installed'}")
        memory = report.get("available_gib")
        suffix = f" · ~{memory:.1f} GiB available" if memory is not None else ""
        print(f"  GPU RAM  {report.get('gpu_gib') or '?'} GiB{suffix}")
        print(f"  Cache    {report['free_bytes'] / 2**30:.1f} GiB free · {len(report['cached'])} models")
        if report.get("compact_qwen4"):
            print("  Qwen4    Compatible IQ2_S weights cached")
        for issue in issues:
            print(f"  Action   {issue}")
        if not issues and report["native"] and report.get("recommended_model"):
            print(f"  By RAM   ygaraty run {report['recommended_model']} --remote {name}")
    return int(bool(issues))


def run_doctor(args) -> int:
    if getattr(args, "remote", None):
        return remote_doctor(args.remote, args.json)
    report = collect_doctor_report()
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
        return 0
    print("Ygaraty Doctor")
    print(f"  System:   {report['os']} ({report['arch']}), Python {report['python']}")
    ram = f"{report['ram_gib']} GiB" if report["ram_gib"] is not None else "unknown"
    available = report.get("available_ram_gib")
    suffix = f" · ~{available} GiB available" if available is not None else ""
    print(f"  Memory:   {ram}{suffix}")
    print(f"  Deno:     {report['deno'] or 'not installed (optional; native Metal/Vulkan runs without Deno)'}")
    if report["os"] == "Darwin":
        print(f"  Metal:    {'ready (clang + arm64)' if report['metal_toolchain'] else 'unavailable'}")
    elif report["os"] == "Linux":
        print(f"  Vulkan:   {'ready (glslc + gcc + libvulkan)' if report['vulkan_toolchain'] else 'incomplete (need glslc, gcc, libvulkan)'}")
    print(f"  Backend:  {report['recommended_backend']} · {len(report['cached_stages'])} cached stages")
    if report["recommended_model"]:
        print(f"  By RAM:   ygaraty run {report['recommended_model']}")
    else:
        print("  Check RAM requirements with ygaraty models before choosing workers.")
    return 0


def run_bench(args) -> int:
    from .checkpoints.qwen4_gguf import Model
    from .checkpoints.source import resolve_model_source

    layout = resolve_model_source(args.model, quant=getattr(args, "quant", None))
    if layout is None:
        from .catalog import unknown_model

        raise unknown_model(args.model)
    artifact = native_build.ensure_native_stage(getattr(args, "backend", "auto"))
    if artifact is None:
        raise ValueError("ygaraty bench requires Native Metal (macOS arm64) or Native Vulkan (Linux)")

    with Model(layout.gguf) as model:
        manifest = model.manifest()
    total_layers = manifest["config"]["layers"]
    first = getattr(args, "first_layer", 0)
    last = getattr(args, "last_layer", None) or total_layers
    ctx_len = getattr(args, "context", 4096)
    steps = getattr(args, "steps", 30)

    prefix = "qwen4_vulkan_stage" if artifact.backend == "vulkan" else "qwen4_metal_stage"
    lib = ctypes.CDLL(str(artifact.library))
    create_fn = getattr(lib, f"{prefix}_create")
    forward_fn = getattr(lib, f"{prefix}_forward")
    destroy_fn = getattr(lib, f"{prefix}_destroy")
    create_fn.restype = ctypes.c_void_p
    create_fn.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    forward_fn.restype = ctypes.c_int32
    forward_fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
    ]
    destroy_fn.argtypes = [ctypes.c_void_p]

    with tempfile.TemporaryDirectory(prefix="yg-bench-") as tmp:
        man_path = Path(tmp) / "manifest.json"
        man_path.write_text(json.dumps(manifest), encoding="utf-8")
        t0 = time.perf_counter()
        handle = create_fn(
            str(artifact.shader_dir).encode(),
            str(man_path).encode(),
            first,
            last,
            ctx_len,
            4,
        )
        load_s = time.perf_counter() - t0
        if not handle:
            raise ValueError(f"{prefix}_create failed")
        try:
            tok = (ctypes.c_uint32 * 1)(14556)
            ple = (ctypes.c_float * 2048)()
            out_tok = (ctypes.c_uint32 * 4)() if last == total_layers else None
            out_hid = (ctypes.c_float * 8192)() if last < total_layers else None
            for _ in range(3):
                forward_fn(handle, tok, ple, 1, None, out_tok, out_hid, 0)
            times = []
            for _ in range(steps):
                s = time.perf_counter()
                rc = forward_fn(handle, tok, ple, 1, None, out_tok, out_hid, 0)
                if rc != 0:
                    raise ValueError(f"{prefix}_forward failed ({rc})")
                times.append((time.perf_counter() - s) * 1000.0)
        finally:
            destroy_fn(handle)

    med_ms = statistics.median(times)
    min_ms = min(times)
    tok_s = 1000.0 / med_ms
    psi = None
    if Path("/proc/pressure/memory").is_file():
        psi = Path("/proc/pressure/memory").read_text().splitlines()[0]

    result = dict(
        model=layout.gguf.name,
        quant=layout.quant,
        backend=artifact.backend,
        layers=[first, last],
        context=ctx_len,
        steps=steps,
        load_s=round(load_s, 2),
        median_ms=round(med_ms, 2),
        min_ms=round(min_ms, 2),
        tok_s=round(tok_s, 2),
        mem_psi=psi,
    )
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
        return 0
    print(f"Benchmark: {result['model']} ({result['backend']}, layers {first}..{last}, ctx {ctx_len})")
    print(f"  Load time:   {result['load_s']:.2f} s")
    print(f"  Decode:      {result['median_ms']:.2f} ms median ({result['min_ms']:.2f} ms min) -> {result['tok_s']:.2f} tok/s")
    if psi:
        print(f"  MEM_PSI:     {psi}")
    return 0


def format_connect_snippets(
    api_url: str,
    model: str = "qwen4",
    api_key: str = "local",
    client: str = "all",
) -> str:
    blocks = {}
    blocks["curl"] = (
        "# curl\n"
        f"curl {api_url}/chat/completions \\\n"
        '  -H "Content-Type: application/json" \\\n'
        f'  -H "Authorization: Bearer {api_key}" \\\n'
        f"  -d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello!\"}}]}}'"
    )
    blocks["openai"] = (
        "# Python (openai SDK)\n"
        "from openai import OpenAI\n"
        f'client = OpenAI(base_url="{api_url}", api_key="{api_key}")\n'
        f'resp = client.chat.completions.create(model="{model}", messages=[{{"role": "user", "content": "Hello!"}}])\n'
        "print(resp.choices[0].message.content)"
    )
    blocks["continue"] = (
        "# Continue / Cline / OpenAI-compatible IDE\n"
        + json.dumps(
            {
                "title": f"Ygaraty ({model})",
                "provider": "openai",
                "model": model,
                "apiBase": api_url,
                "apiKey": api_key,
            },
            indent=2,
        )
    )
    blocks["cursor"] = (
        "# Cursor (Settings -> Models -> Override OpenAI Base URL)\n"
        f"  Base URL: {api_url}\n"
        f"  API Key:  {api_key}\n"
        f"  Model:    {model}"
    )
    if client != "all":
        return blocks[client]
    return "\n\n".join(blocks.values())


def run_connect(args) -> int:
    api_url = getattr(args, "url", None)
    model = getattr(args, "model", None) or "qwen4"
    api_key = getattr(args, "key", None)
    if not api_url:
        sessions = daemon.load_sessions(prune=True)
        entry = daemon._resolve_target(sessions, getattr(args, "target", None))
        entry = daemon.current_session(entry)
        api_url = entry["api_url"]
        if not api_url:
            raise ValueError("Server still starting. Check ygaraty logs and retry.")
        model = getattr(args, "model", None) or entry["model"]
        if not entry.get("no_auth") and not api_key:
            print(f"Use the owner key from {Path(entry['workspace']) / 'keys/owner.key'}")
            api_key = "YOUR_OWNER_KEY"
    api_key = api_key or "local"
    print(format_connect_snippets(api_url, model=model, api_key=api_key, client=args.client))
    return 0


def add_parsers(commands):
    doc = commands.add_parser("doctor", help="Check GPU, toolchain, RAM, and recommended settings")
    doc.add_argument("--remote", metavar="NAME", help="Check a configured SSH worker")
    doc.add_argument("--json", action="store_true", help="Output diagnostics as JSON")

    bench = commands.add_parser("bench", help="Run a quick local decode benchmark on a model")
    bench.add_argument("model", help="Local .gguf, local HF folder, or HF repo (org/repo[:QUANT])")
    bench.add_argument("--quant", help="Quantization selector (e.g. IQ2_S, Q4_K_M)")
    bench.add_argument("--backend", choices=("auto", "metal", "vulkan"), default="auto")
    bench.add_argument("--steps", type=int, default=30, help="Decode steps to measure (default: 30)")
    bench.add_argument("--context", type=int, default=4096, help="KV cache context length (default: 4096)")
    bench.add_argument("--first-layer", type=int, default=0, help="First layer index (default: 0)")
    bench.add_argument("--last-layer", type=int, default=None, help="Last layer index (default: all)")
    bench.add_argument("--json", action="store_true", help="Output benchmark results as JSON")

    conn = commands.add_parser("connect", help="Print ready-to-paste client snippets (curl, OpenAI SDK, Cursor, Continue)")
    conn.add_argument("target", nargs="?", help="Background session ID, port, or PID")
    conn.add_argument("--client", choices=("all", "curl", "openai", "continue", "cursor"), default="all")
    conn.add_argument("--url", help="Explicit OpenAI API base URL (overrides background session lookup)")
    conn.add_argument("--model", help="Model ID (default: qwen4)")
    conn.add_argument("--key", help="Insert this key into printed examples (otherwise uses a placeholder for private sessions)")
