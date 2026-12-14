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


def compact_qwen4():
    """Find a cached IQ2_S trunk and matching PLE table."""
    from ygaraty.backends.webgpu.checkpoints.qwen4_ple import NgramConfig
    from ygaraty.backends.webgpu.checkpoints.source import read_header

    models = Path.home() / ".cache/ygaraty/models"
    for first in sorted(
        models.glob("qwen4-35b-a3b*/*IQ2_S-00001-of-00002.gguf")
    ):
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
            if not path.is_file():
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
    """The peer's stdout is reserved for its private handshake."""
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
        processor=processor,
        available_ram_gib=ram,
        available_vram_gib=available,
        gpu_reclaim_gib=counters.get("gpu_reclaim_gib"),
        unified_memory=unified,
    )


def check():
    from ygaraty.backends.webgpu import diagnostics, models_cache

    report = diagnostics.collect_doctor_report()
    root = Path.home() / ".cache/ygaraty"
    while not root.exists():
        root = root.parent
    from ygaraty.backends.webgpu.checkpoints import source

    cache = getattr(source, "hf_cache_root", lambda: root / "hf")().resolve()
    while not cache.exists():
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
    print(
        json.dumps(
            dict(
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
    from ygaraty.backends.webgpu.checkpoints.gguf_remote import read_header
    from ygaraty.backends.webgpu.checkpoints.qwen4_gguf import Model

    path = job.get("checkpoint")
    first, layout = _resolve_qwen4_gguf(SimpleNamespace(
        model="qwen4-35b-a3b", checkpoint=Path(path).expanduser() if path else None,
        quant=job.get("quant"), gguf="model.gguf", json=True,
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
    child = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=errors,
        stderr=errors,
        start_new_session=True,
    )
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
    if job.get("inventory"):
        print(json.dumps(inventory()))
    elif job.get("check"):
        check()
    elif job.get("qwen4_metadata"):
        import contextlib

        with contextlib.redirect_stdout(sys.stderr):
            metadata = qwen4_metadata(job)
        print(json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    elif job.get("update"):
        sys.exit(update_runtime(job))
    else:
        run(job)
