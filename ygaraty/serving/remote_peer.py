"""Small SSH stdio peer. The installed remote package performs inference."""

import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


# Older installed workers can mistake a macOS resource fork for the actual
# quant. Apply the same exclusion during SSH inventory and in the run child.
CACHE_HOOK = r"""
from ygaraty.backends.webgpu.checkpoints import source as _cache_source
if not hasattr(_cache_source, "_is_appledouble") and hasattr(_cache_source, "_group_gguf_paths"):
    _original_group = _cache_source._group_gguf_paths
    def _group_models(paths):
        return _original_group([p for p in paths if not p.name.startswith("._")])
    _cache_source._group_gguf_paths = _group_models
"""

# Ship the callback with the SSH peer so older installed workers also report
# progress. Only fixed phase codes and numbers share the pipe with the key or JSON.
DOWNLOAD_HOOK = CACHE_HOOK + r"""
import os
from ygaraty.checkpoints import source as _download_source

def _report_download(done, total, rate):
    frame = f"@download {done:d} {total:d} {rate:.2f}\n"
    os.write(_download_fd, frame.encode("ascii"))

_download_source.transfer = _report_download

import http.client
import socket
import urllib.request

def _connect_worker(address, timeout, source_address=None):
    # A black-holed route can otherwise consume the full read timeout per IP.
    addresses = socket.getaddrinfo(*address, type=socket.SOCK_STREAM)
    if not addresses:
        raise OSError("No address for worker download")
    # Try the other address family before retrying the same broken route.
    alternate = next((i for i, a in enumerate(addresses) if a[0] != addresses[0][0]), None)
    if alternate is not None:
        addresses.insert(1, addresses.pop(alternate))
    for i, (family, kind, proto, _, target) in enumerate(addresses):
        try:
            sock = socket.socket(family, kind, proto)
            try:
                sock.settimeout(min(2, timeout) if i + 1 < len(addresses) else timeout)
                if source_address:
                    sock.bind(source_address)
                sock.connect(target)
                sock.settimeout(timeout)
                return sock
            except BaseException:
                sock.close()
                raise
        except OSError:
            if i + 1 == len(addresses):
                raise
            os.write(_download_fd, b"@retry\n")

class _WorkerHTTPS(http.client.HTTPSConnection):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_worker

class _WorkerHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        return self.do_open(_WorkerHTTPS, request)

def _worker_open(request, timeout):
    phase = b"@metadata\n" if request.selector.startswith("/api/") else b"@connecting\n"
    os.write(_download_fd, phase)
    return urllib.request.build_opener(_WorkerHandler()).open(request, timeout=timeout)

def _with_worker_opener(fn):
    def call(*args, **kwargs):
        if kwargs.get("opener") is None:
            kwargs["opener"] = _worker_open
        return fn(*args, **kwargs)
    return call

_download_source._list_hf_ggufs = _with_worker_opener(_download_source._list_hf_ggufs)
_download_source._download_hf_file = _with_worker_opener(_download_source._download_hf_file)
"""


def compact_qwen4():
    """Find a cached IQ2_S trunk and matching PLE table."""
    from ygaraty.checkpoints.qwen4_ple import NgramConfig
    from ygaraty.checkpoints.source import read_header

    models = Path.home() / ".cache/ygaraty/models"
    for first in sorted(
        models.glob("qwen4-35b-a3b*/*IQ2_S-00001-of-00002.gguf")
    ):
        if first.name.startswith("._"):
            continue
        header = read_header(first)
        config = NgramConfig.from_header(header)
        rows = max(o + n for o, n in zip(config.offsets, config.sizes))
        key = header.tensors[
            f"blk.{header.get('ple.layers')[0]}.ple_key.weight"
        ]
        for path in [
            first.with_name(first.name.replace("-00001-", "-00002-")),
            *sorted(models.glob("qwen4-35b-a3b/*/*-00002-of-*.gguf")),
        ]:
            if path.name.startswith("._") or not path.is_file():
                continue
            table = read_header(path).tensors.get(
                "per_layer_token_embd.weight"
            )
            source = path.with_name(path.name.replace("-00002-", "-00001-"))
            if (
                table
                and source.is_file()
                and table.kind in {"IQ4_NL", "Q8_0", "BF16"}
                and len(table.shape) == 2
                and table.shape[0] >= rows
                and table.shape[1] * len(config.offsets) == key.shape[-1]
                and table.offset + table.nbytes <= path.stat().st_size
                and NgramConfig.from_header(read_header(source)) == config
            ):
                return str(first), str(path)
    return None


def diagnostics_tail(text):
    """Keep process diagnostics separate from progress and the private handshake."""
    for line in text.splitlines()[-60:]:
        if re.search(
            r"(?i)key|https?://|secret|bearer|password|token\s*[:=]"
            r"|credential|authorization",
            line,
        ):
            continue
        if re.search(
            r"(?i)error:|^ygaraty-qwen4-worker:|^Qwen4 warmup"
            r"|^\[metal|^Coordinator HTTP|^Native contributor:|^C agent:"
            r"|^GPU admission failed:|^Reservation declined:|^\[vk_stage\]"
            r"|^Resolved tape |^\w+Error:",
            line,
        ):
            yield line[:320]


def uncounted_gpu_kib(mem, zones, page_kib):
    """Bound GPU reclaim by excluding any possible overlap with MemAvailable."""
    # Lower bound on Linux si_mem_available without GPU or slab reclaim:
    # free + file cache minus low watermarks and the upper bound on reserves.
    reserve = 0
    groups = re.split(r"(?m)^Node \d+, zone\s+", zones)[1:]
    if not groups:
        return 0
    for group in groups:
        low = re.search(r"(?m)^\s*low\s+(\d+)", group)
        high = re.search(r"(?m)^\s*high\s+(\d+)", group)
        protection = re.search(r"protection: \(([0-9, ]+)\)", group)
        if not (low and high and protection):
            return 0
        reserve += (
            int(low[1]) + int(high[1]) + max(map(int, protection[1].split(",")))
        )
    baseline = (
        mem["MemFree"]
        + mem["Active(file)"]
        + mem["Inactive(file)"]
        - reserve * page_kib
    )
    overlap = max(0, mem["MemAvailable"] - baseline)
    return max(
        0,
        min(mem["GPUReclaim"] - overlap, mem["MemTotal"] - mem["MemAvailable"]),
    )


def linux_memory():
    try:
        mem = {
            key: int(value)
            for key, value in re.findall(
                r"(?m)^([^:\n]+):\s+(\d+) kB", Path("/proc/meminfo").read_text()
            )
        }
    except (OSError, ValueError):
        return {}
    result = {}
    if "MemAvailable" in mem:
        result["available_ram_gib"] = mem["MemAvailable"] / 2**20
    if "GPUReclaim" in mem:
        result["gpu_reclaim_gib"] = mem["GPUReclaim"] / 2**20
        try:
            zones = Path("/proc/zoneinfo").read_text()
            result["gpu_reclaim_extra_gib"] = (
                uncounted_gpu_kib(
                    mem, zones, os.sysconf("SC_PAGE_SIZE") // 1024
                )
                / 2**20
            )
        except (KeyError, OSError, ValueError):
            pass
    return result


def gpu_memory(report):
    memory = None
    shared = 0
    shared_free = None
    available = None
    if report["os"] == "Darwin" and report["arch"] == "arm64":
        memory = report["ram_gib"]
        available = report.get("available_ram_gib")
        if available is None and shutil.which("vm_stat"):
            stats = subprocess.check_output(["vm_stat"], text=True)
            page_size = int(stats.split("page size of ")[1].split()[0])
            pages = sum(
                int(line.split(":")[1].strip().rstrip("."))
                for line in stats.splitlines()
                if line.startswith(("Pages free:", "Pages inactive:"))
            )
            available = round(pages * page_size / 2**30, 2)
    else:
        totals = Path("/sys/class/drm").glob(
            "card*/device/mem_info_vram_total"
        )
        devices = [
            (int(p.read_text()), p.parent) for p in totals if p.is_file()
        ]
        if devices:
            total, device = max(devices)
            memory = round(total / 2**30, 2)
            used = device / "mem_info_vram_used"
            if used.exists():
                available = max(0, total - int(used.read_text())) / 2**30
            # The native Vulkan worker can allocate host-visible GTT memory.
            gtt = device / "mem_info_gtt_total"
            if gtt.is_file():
                shared = int(gtt.read_text()) / 2**30
                used = device / "mem_info_gtt_used"
                if used.is_file():
                    shared_free = max(0, shared - int(used.read_text()) / 2**30)
                if report.get("available_ram_gib") is None:
                    for line in Path("/proc/meminfo").read_text().splitlines():
                        if line.startswith("MemAvailable:"):
                            report["available_ram_gib"] = int(line.split()[1]) / 2**20
                            break
        elif shutil.which("nvidia-smi"):
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                values = [
                    tuple(map(int, row.split(",")))
                    for row in result.stdout.splitlines()
                ]
                if values:
                    total, free = max(values)
                    memory, available = total / 1024, free / 1024
    return memory, available, shared, shared_free


CHAT_FILES = ("session_chat.html", "public_chat.mjs", "sw.js", "session_stats_view.mjs",
              "vendor/favicon.png", "vendor/ygaraty-symbol.svg", "vendor/ui.css",
              "vendor/chat.webmanifest", "vendor/chat192.png", "vendor/chat512.png")


def fingerprints(root):
    import hashlib

    def digest(paths):
        h = hashlib.sha256()
        for path in paths:
            try:
                h.update(hashlib.sha256(path.read_bytes()).digest())
            except OSError:
                return None
        return h.hexdigest()[:16]

    bdir = _browser_dir(root)
    return dict(chat_hash=digest(bdir / name for name in CHAT_FILES),
                runtime_hash=digest(root / name for name in ("server.py", "factory.py", "http_api.py",
                                                              "model_registry.py", "models.toml")),
                vision=(root.parent.parent / "multimodal/metal_vision.py").is_file())


def _browser_dir(root):
    cand = Path(root) / "browser"
    if cand.is_dir():
        return cand
    from ygaraty.backends.webgpu.browser_assets import BROWSER_ROOT

    return BROWSER_ROOT


def chat_payload(root):
    import base64

    bdir = _browser_dir(root)
    return {name: base64.b64encode((bdir / name).read_bytes()).decode("ascii")
            for name in CHAT_FILES}


def stage_chat(root, folder, files):
    """Overlay only packaged chat assets in a private, per-lease directory."""
    import base64

    if set(files) != set(CHAT_FILES):
        raise ValueError("Invalid chat asset list")
    target = Path(folder) / "browser"
    shutil.copytree(_browser_dir(root), target)
    for name in CHAT_FILES:
        (target / name).write_bytes(base64.b64decode(files[name], validate=True))
    return target


CHAT_HOOK = r"""
import os
if os.getenv("YGARATY_SESSION_BROWSER"):
    import sys
    from pathlib import Path
    from ygaraty.backends.webgpu import browser_assets
    browser_assets.BROWSER_ROOT = Path(os.environ["YGARATY_SESSION_BROWSER"])
    if len(sys.argv) > 2 and sys.argv[2].lower() not in ("qwen4", "qwen4-35b-a3b"):
        from ygaraty.backends.webgpu import server
        server.BROWSER = browser_assets.BROWSER_ROOT
    browser_assets.CHAT_VENDOR.update({
        "/vendor/favicon.png": ("vendor/favicon.png", "image/png"),
        "/vendor/ygaraty-symbol.svg": ("vendor/ygaraty-symbol.svg", "image/svg+xml"),
    })
"""


def dashboard_stats():
    import importlib.util
    import platform

    data = {}
    spec = importlib.util.find_spec("ygaraty")
    if spec and spec.origin:
        root = Path(spec.origin).parent / "backends/webgpu"
        data.update(fingerprints(root))
    try:
        # Count scoped worker processes only. Never return arguments or invites.
        processes = subprocess.check_output(["ps", "-ax", "-o", "command="], text=True, timeout=2)
        runs = str(Path.home() / ".cache/ygaraty/runs/")
        data["jobs"] = sum(
            ("--workspace " + runs in line and "ygaraty" in line and " run " in line)
            or bool(re.search(r"^\S*python[\d.]* -m ygaraty join --runtime ", line, re.I))
            for line in processes.splitlines()
        )
    except (OSError, subprocess.SubprocessError):
        pass
    if platform.system() == "Darwin":
        try:
            data["total_ram_gib"] = int(subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    elif platform.system() == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    data["total_ram_gib"] = int(line.split()[1]) / 2**20
        except (OSError, ValueError, IndexError):
            pass
    cache = Path(os.getenv("YGARATY_HF_CACHE_DIR") or "~/.cache/ygaraty/hf").expanduser().resolve()
    data["offline_cache"] = offline_cache()
    if cache.parts[:2] == ("/", "Volumes") and len(cache.parts) > 2:
        data["volume"] = cache.parts[2]
    while cache != cache.parent and not cache.exists():
        cache = cache.parent
    if not data["offline_cache"] and cache.exists():
        data["cache_free_bytes"] = shutil.disk_usage(cache).free
    return data


def inventory():
    """Lightweight SSH listing, independent of installed Ygaraty and caches."""
    import platform

    system, arch = platform.system(), platform.machine()
    unified = system == "Darwin" and arch == "arm64"
    processor = arch
    ram = available = None
    try:
        if system == "Darwin":
            processor = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip() or arch
        elif system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "model name":
                    processor = value.strip()
                    break
    except (OSError, subprocess.SubprocessError):
        pass
    counters = linux_memory() if system == "Linux" else {}
    ram = counters.get("available_ram_gib")
    try:
        _, available, _, _ = gpu_memory(
            dict(os=system, arch=arch, ram_gib=None, available_ram_gib=ram)
        )
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    if unified:
        ram, available = available, None
    return dict(
        **dashboard_stats(),
        processor=processor,
        available_ram_gib=ram,
        available_vram_gib=available,
        gpu_reclaim_gib=counters.get("gpu_reclaim_gib"),
        unified_memory=unified,
    )


def offline_cache():
    """Distinguish a missing volume from a normal first download."""
    configured = Path(os.environ.get("YGARATY_HF_CACHE_DIR") or "~/.cache/ygaraty/hf").expanduser()
    target = configured.resolve()
    if target.parent != target and target.parts[:2] == ("/", "Volumes") and len(target.parts) > 2:
        volume = Path("/Volumes") / target.parts[2]
        if not volume.is_dir():
            return volume.name
    if any(p.is_symlink() and not p.exists() for p in (configured, *configured.parents)):
        return "external cache"
    return None


def complete_gguf(source, path):
    tensors = source.read_header(path).tensors.values()
    return max((t.offset + t.nbytes for t in tensors), default=float("inf")) <= path.stat().st_size


def model_files(specs):
    """Inspect candidate names, sizes and mismatched headers without downloading or writing."""
    from ygaraty.checkpoints import source

    result = {}
    for spec in specs:
        repo, quant, size = spec["repo"], spec["quant"], spec["size"]
        roots = [
            source.hf_cache_root() / repo.replace("/", "--"),
            *source.standard_hf_hub_dirs(repo),
        ]
        models = Path.home() / ".cache/ygaraty/models"
        for name in (spec["name"], repo.split("/")[-1], spec["name"] + "-iq2s"):
            roots.append(models / name)
        quants, missing = set(), set()
        projector = False
        progress = 0
        for root in roots:
            if not root.is_dir():
                continue
            files = [p for pattern in ("*.gguf*", "*/*.gguf*") for p in root.glob(pattern)
                     if not p.name.startswith("._") and p.is_file()]
            weights = []
            groups = {}
            partial = {}
            for path in files:
                name = path.name.removesuffix(".part")
                if not name.endswith(".gguf"):
                    continue
                try:
                    length = path.stat().st_size
                except OSError:
                    continue
                if "mmproj" in name.lower():
                    projector |= path.name == name and length > 0
                    continue
                if source._is_sidecar_gguf(name):
                    continue
                if path.name == name and length:
                    weights.append(path)
                if source._extract_quant(str(path.relative_to(root))) != quant:
                    continue
                match = source.SPLIT_RE.match(name)
                key = path
                if match:
                    count = int(match["total"])
                    if count > 1024:
                        continue
                    key = (path.parent, match["stem"], count)
                    parts = groups.setdefault(key, {})
                    if name == path.name and length:
                        parts[int(match["idx"])] = length
                if path.name != name:
                    if not path.with_name(name).exists():
                        partial[key] = partial.get(key, 0) + length
            for (_, stem, count), parts in groups.items():
                missing.update(f"{stem}-{i:05d}-of-{count:05d}.gguf"
                               for i in range(1, count + 1) if i not in parts)
            for label, first, shards in source._group_gguf_paths(weights):
                q = source._extract_quant(f"{first.parent.name}/{label}")
                if not q:
                    continue
                try:
                    total = sum(p.stat().st_size for p in shards)
                except OSError:
                    continue
                if q == quant and total != size:
                    # An older complete revision can differ from the registry size.
                    try:
                        if not all(complete_gguf(source, shard) for shard in shards):
                            continue
                    except (OSError, EOFError, ValueError, KeyError):
                        continue
                quants.add(q)
            if root == roots[0]:
                progress = max((partial.get(key, 0) + sum(groups.get(key, {}).values())
                                for key in groups.keys() | partial.keys()), default=0)
        hit = quant in quants
        result[spec["name"]] = dict(quants=sorted(quants), projector=projector,
            missing_shards=[] if hit else sorted(missing),
            remaining_bytes=0 if hit else size - (progress if progress < size else 0))
    return result


def check(specs=None):
    exec(CACHE_HOOK, {})
    from ygaraty.backends.webgpu import diagnostics, models_cache

    offline = offline_cache()
    if offline:
        os.environ["YGARATY_HF_CACHE_DIR"] = str(Path.home() / ".cache/ygaraty/hf-internal")
    report = diagnostics.collect_doctor_report()
    root = Path.home() / ".cache/ygaraty"
    while root != root.parent and not root.exists():
        root = root.parent
    from ygaraty.checkpoints import source

    cache = getattr(source, "hf_cache_root", lambda: root / "hf")().resolve()
    while cache != cache.parent and not cache.exists():
        cache = cache.parent
    runs = Path.home() / ".cache/ygaraty/runs"
    prepared = [p.parent.name for p in runs.glob("*/bootstrap.json")
                if re.fullmatch("[a-f0-9]{20}", p.parent.name)]
    if report["os"] == "Linux":
        report.update(linux_memory())
    memory, available, shared, shared_free = gpu_memory(report)
    cached = []
    for row in models_cache.list_cached_models():
        item = {k: row[k] for k in ("name", "quants", "size_bytes")}
        # Folder sizes include other quants, sidecars and partial downloads.
        if hasattr(source, "cached_layout") and "/" in row["name"]:
            sizes = {}
            for quant in row["quants"]:
                layout = source.cached_layout(row["name"], quant)
                if layout:
                    sizes[quant] = sum(p.stat().st_size for p in layout.shards)
            item["quant_bytes"] = sizes
        cached.append(item)
    version = subprocess.check_output(
        [sys.executable, "-m", "ygaraty", "--version"], text=True
    ).strip()
    backend = report["recommended_backend"]
    from ygaraty.backends.webgpu import cli

    _, parser = cli.build_parser()
    commands = parser.choices
    required = {
        "run": {
            "--workers",
            "--warmup",
            "--workspace",
            "--no-terminal-chat",
            "--backend",
            "--slots",
            "--speculative",
            "--route",
            "--host",
            "--port",
        },
        "join": {"--runtime"},
    }
    missing = {
        name: sorted(flags.difference(commands[name]._option_string_actions))
        for name, flags in required.items()
        if name in commands
    }
    compact = None
    if backend == "metal" and 0 < (memory or 0) <= 24:
        try:
            compact = compact_qwen4()
        except (
            ImportError,
            ValueError,
            OSError,
            KeyError,
            TypeError,
            IndexError,
            EOFError,
        ):
            pass
    from ygaraty.backends.webgpu import browser_assets

    print(
        json.dumps(
            dict(
                **fingerprints(Path(browser_assets.__file__).resolve().parent),
                mode_flags=sorted({"--mode", "--vision-placement"} & set(commands["run"]._option_string_actions)) if "run" in commands else [],
                model_files=model_files(specs) if specs else {},
                version=version,
                system=report.get("os"),
                arch=report.get("arch"),
                recommended_model=report.get("recommended_model"),
                available_ram_gib=report.get("available_ram_gib"),
                commands=sorted(commands),
                missing=missing,
                split="join" in commands and "launch" in commands,
                compact_qwen4=compact,
                python=report["python"],
                backend=backend,
                native=bool(report.get(backend + "_toolchain")),
                deno=report.get("deno"),
                ram_gib=report["ram_gib"],
                gpu_gib=memory,
                available_gib=available,
                shared_gib=shared,
                shared_free_gib=shared_free,
                gpu_reclaim_gib=report.get("gpu_reclaim_gib"),
                gpu_reclaim_extra_gib=report.get("gpu_reclaim_extra_gib"),
                free_bytes=shutil.disk_usage(root).free,
                offline_cache=offline,
                metadata_repos=[
                    folder.name.replace("--", "/")
                    for folder in cache.glob("*") if (folder / "config.json").is_file()
                    and (folder / "tokenizer.json").is_file()
                ] if offline and cache == source.hf_cache_root() else [],
                cache_free_bytes=shutil.disk_usage(cache).free,
                shared_disk=cache.stat().st_dev == root.stat().st_dev,
                prepared=prepared,
                cached=cached,
            )
        )
    )


def update_runtime(job):
    """Run only the remote installation's own managed updater."""
    try:
        from ygaraty import update
        from ygaraty.backends.webgpu import daemon

        update.installation_root()
    except (ImportError, AttributeError, ValueError) as error:
        print(f"Remote updater unavailable: {error}", file=sys.stderr)
        return 1
    if any(
        daemon._is_alive(row.get("pid"))
        for row in daemon.load_sessions(prune=False).values()
    ):
        print(
            "Stop background sessions on the remote host first. "
            "Run ygaraty ps there to see them.",
            file=sys.stderr,
        )
        return 1
    if job["dry_run"]:
        print("Installer-managed runtime found. No changes made.")
        return 0
    return update.main(["--ref", job["ref"]])


def qwen4_metadata(job):
    """Resolve and fingerprint weights here. Only send the tokenizer and plan inputs."""
    import hashlib
    from types import SimpleNamespace

    from ygaraty.backends.native.qwen4_launch import _resolve_qwen4_gguf
    from ygaraty.checkpoints.gguf_remote import read_header
    from ygaraty.checkpoints.qwen4_gguf import Model

    path = job.get("checkpoint")
    first, layout = _resolve_qwen4_gguf(SimpleNamespace(
        model="qwen4-35b-a3b", checkpoint=Path(path).expanduser() if path else None,
        quant=job.get("quant"), gguf="model.gguf", json=False,
    ))
    ngram = job.get("ngram") or (layout and layout.ngram_gguf)
    if ngram:
        os.environ["YGARATY_QWEN4_NGRAM_GGUF"] = str(ngram)
    with Model(first) as model:
        manifest = model.manifest()
    hashes = []
    for shard in manifest.pop("paths"):
        with open(shard, "rb") as source:
            hashes.append(hashlib.file_digest(source, "sha256").hexdigest())
    header = read_header(first, include_tokenizer=True)
    vocab = {k: header.metadata[k] for k in (
        "general.architecture", "tokenizer.ggml.pre", "tokenizer.ggml.tokens"
    )}
    return dict(version=1, manifest=manifest, shards=hashes, vocab=vocab,
                checkpoint=str(first.resolve()), ngram=str(ngram) if ngram else None)


def run(job):
    if "chat_files" not in job:
        return run_child(job)
    from ygaraty.backends.webgpu import browser_assets

    with tempfile.TemporaryDirectory(prefix="ygaraty-chat-") as folder:
        root = Path(browser_assets.__file__).parent
        browser = stage_chat(root, folder, job.pop("chat_files"))
        return run_child(job, browser)


def run_child(job, browser=None):
    # The SSH pipe is a lease. An EOF or missed heartbeat releases this job.
    cmd = [sys.executable, "-m", "ygaraty", *job["args"]]
    for option in ("--checkpoint", "--bundle"):
        if option in cmd:
            index = cmd.index(option) + 1
            cmd[index] = os.path.expanduser(cmd[index])
    if job.get("ngram"):
        os.environ["YGARATY_QWEN4_NGRAM_GGUF"] = job["ngram"]
    if job.get("gguf"):
        os.environ["YGARATY_GGUF"] = str(Path(job["gguf"]).expanduser())
    if job.get("invite"):
        cmd.append(job["invite"])
    key = None
    if job.get("workspace"):
        workspace = Path.home() / ".cache/ygaraty/runs" / job["workspace"]
        cmd.extend(["--workspace", str(workspace)])
        key = workspace / "keys/owner.key"
    with socket.socket() as test:
        if key:
            test.bind(("127.0.0.1", job["port"]))
    errors = tempfile.TemporaryFile()
    pass_fds = ()
    if key:
        # Keep child logs private. Only the download callback writes to SSH.
        fd = os.dup(sys.stdout.fileno())
        pass_fds = (fd,)
        script = f"_download_fd = {fd}\n" + DOWNLOAD_HOOK + CHAT_HOOK + (
            "import runpy\nrunpy.run_module('ygaraty', run_name='__main__', alter_sys=True)"
        )
        cmd[1:3] = ["-c", script]
    try:
        child = subprocess.Popen(
            cmd, pass_fds=pass_fds,
            env=dict(os.environ, YGARATY_SESSION_BROWSER=str(browser)) if browser else None,
            stdin=subprocess.DEVNULL,
            stdout=errors,
            stderr=errors,
            start_new_session=True,
        )
    finally:
        for fd in pass_fds:
            os.close(fd)
    try:
        if not key:
            print("joined", flush=True)
        while child.poll() is None:
            if key and key.is_file():
                value = key.read_text().strip()
                try:
                    with socket.create_connection(
                        ("127.0.0.1", job["port"]), timeout=1
                    ):
                        listening = True
                except OSError:
                    listening = False
                if value and listening:
                    print(value, flush=True)
                    key = None
            if select.select([sys.stdin], [], [], 25)[0]:
                if not sys.stdin.buffer.readline():
                    break
            else:
                # The laptop may have slept longer than the lease. Tell its
                # supervisor that this was transport loss, not a model crash.
                print("SSH heartbeat expired", file=sys.stderr)
                sys.exit(255)
        if child.poll() is not None:
            errors.seek(0)
            for line in diagnostics_tail(
                errors.read().decode(errors="replace")
            ):
                print(line, file=sys.stderr)
            sys.exit(child.returncode or 1)
    finally:
        errors.close()
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    os.umask(0o077)
    job = json.loads(sys.stdin.buffer.readline())
    if job.get("internal_cache"):
        os.environ["YGARATY_HF_CACHE_DIR"] = str(Path.home() / ".cache/ygaraty/hf-internal")
    if job.get("inventory"):
        print(json.dumps(inventory()))
    elif job.get("check"):
        check(job.get("catalog"))
    elif job.get("qwen4_metadata"):
        import contextlib

        with contextlib.redirect_stdout(sys.stderr):
            metadata = qwen4_metadata(job)
        print(json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    elif job.get("update"):
        sys.exit(update_runtime(job))
    else:
        run(job)
