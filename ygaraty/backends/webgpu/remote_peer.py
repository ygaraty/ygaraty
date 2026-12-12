"""Small SSH stdio peer. The installed remote package performs inference."""

import json
import os
import re
import select
import tempfile
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path


def check():
    from ygaraty.backends.webgpu import diagnostics, models_cache

    report = diagnostics.collect_doctor_report()
    root = Path.home() / ".cache/ygaraty"
    while not root.exists():
        root = root.parent
    memory = None
    shared = 0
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
    cached = [
        {k: row[k] for k in ("name", "quants", "size_bytes")}
        for row in models_cache.list_cached_models()
    ]
    version = subprocess.check_output(
        [sys.executable, "-m", "ygaraty", "--version"], text=True
    ).strip()
    backend = report["recommended_backend"]
    print(
        json.dumps(
            dict(
                version=version,
                python=report["python"],
                backend=backend,
                native=bool(report.get(backend + "_toolchain")),
                ram_gib=report["ram_gib"],
                gpu_gib=memory,
                available_gib=available,
                shared_gib=shared,
                free_bytes=shutil.disk_usage(root).free,
                cached=cached,
            )
        )
    )


def run(job):
    # The SSH pipe is a lease. An EOF or missed heartbeat releases this job.
    cmd = [sys.executable, "-m", "ygaraty", *job["args"]]
    for option in ("--checkpoint", "--bundle"):
        if option in cmd:
            index = cmd.index(option) + 1
            cmd[index] = os.path.expanduser(cmd[index])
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
                break
        if child.poll() is not None:
            errors.seek(0)
            for line in (
                errors.read().decode(errors="replace").splitlines()[-12:]
            ):
                if "error:" in line.lower() and not re.search(
                    r"[?#&](?:key|owner)=|https?://|secret|bearer", line, re.I
                ):
                    print(line[:320], file=sys.stderr)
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
    if job.get("check"):
        check()
    else:
        run(job)
