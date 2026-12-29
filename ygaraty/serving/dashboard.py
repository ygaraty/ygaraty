"""Read-only SSH dashboard. Only public, allowlisted telemetry leaves the probe."""

import http.client
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ygaraty.backends.webgpu import browser_assets

from . import daemon, remote_peer

GIB = 1 << 30


def telemetry(info):
    local = remote_peer.fingerprints(Path(browser_assets.__file__).resolve().parent)
    data = {}
    for key in ("runtime_hash", "chat_hash"):
        if key in info:
            data[key.replace("_hash", "_matches")] = info[key] == local[key]
    for key in ("cache_free_bytes", "jobs", "total_ram_gib"):
        value = info.get(key)
        if type(value) in (float, int) and 0 <= value < 2**64:
            data[key] = value
    for key in ("volume", "offline_cache"):
        value = info.get(key)
        if isinstance(value, str) and re.fullmatch(r"[\w. -]{1,64}", value):
            data[key] = value
    if type(info.get("vision")) is bool:
        data["vision"] = info["vision"]
    return data


def workers(row, monitor=None):
    """Use only the managed loopback endpoint. Never forward a key on a redirect."""
    if row.get("state") != "ready":
        return []
    conn = http.client.HTTPConnection("127.0.0.1", row["port"], timeout=2)
    try:
        key = (Path(row["workspace"]) / "keys/owner.key").read_text().strip()
        conn.request(
            "GET", "/v1/session", headers={"Authorization": "Bearer " + key}
        )
        response = conn.getresponse()
        if response.status == 200:
            info = json.loads(response.read(1 << 20))["details"]
            if monitor is not None:
                monitor.update(info)
            row["vision"] = "image" in info.get("modalities", [])
            return info["workers"]
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        http.client.HTTPException,
    ):
        pass
    finally:
        conn.close()
    return []


def assignments(names):
    rows = []
    for entry in daemon.load_sessions(prune=False).values():
        if not names.intersection((entry.get("remote") or "").split(",")):
            continue
        if not daemon._is_alive(entry["pid"]):
            continue
        if entry.get("identity") and entry["identity"] != daemon._identity(
            entry["pid"]
        ):
            continue
        rows.append(daemon.current_session(entry))
    result = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row, stages in zip(rows, pool.map(workers, rows)):
            for i, name in enumerate(row["remote"].split(",")):
                stage = (
                    stages[i]
                    if isinstance(stages, list) and i < len(stages)
                    else {}
                )
                if not isinstance(stage, dict):
                    stage = {}
                size = stage.get("allocated_bytes")
                peak = stage.get("gpuPeakBytes") or stage.get("gpu_peak_bytes")
                layers = stage.get("layers")
                item = dict(
                    session=row["id"],
                    model=row["model"],
                    state=row["state"],
                    port=row["port"],
                    stage=chr(65 + i),
                    vision=row.get("vision"),
                )
                if (
                    isinstance(layers, list)
                    and len(layers) == 2
                    and all(type(n) is int for n in layers)
                ):
                    item["layers"] = layers
                for field, value in (
                    ("allocated_bytes", size),
                    ("gpu_peak_bytes", peak),
                ):
                    if type(value) is int and value >= 0:
                        item[field] = value
                result.setdefault(name, []).append(item)
    return result


def enrich(rows):
    sessions = assignments(set(rows))
    for name, row in rows.items():
        row["sessions"] = sessions.get(name, [])
        warnings = row["warnings"] = []
        if row.get("status") != "online":
            if row["sessions"]:
                warnings.append("assigned worker unreachable")
            continue
        free, total = row.get("available_ram_gib"), row.get("total_ram_gib")
        if total and free is not None:
            row["memory_pressure"] = (
                "high"
                if free < total * 0.1
                else "moderate"
                if free < total * 0.25
                else "low"
            )
        if row.get("runtime_matches") is False:
            warnings.append("installed runtime differs")
        if row.get("chat_matches") is False:
            warnings.append("chat differs · sync on next remote launch")
        if row.get("jobs", 0) > len(row["sessions"]):
            warnings.append("possible orphan or another coordinator")
        if row.get("offline_cache"):
            warnings.append(f"{row['offline_cache']} offline")


def details(name, row):
    parts = []
    if "latency_ms" in row:
        parts.append(f"SSH {row['latency_ms']} ms")
    if row.get("memory_pressure"):
        parts.append("RAM pressure " + row["memory_pressure"] + " (est.)")
    if "cache_free_bytes" in row:
        parts.append(
            f"{row.get('volume', 'cache')} {row['cache_free_bytes'] / GIB:.1f} GiB free"
        )
    if "vision" in row:
        parts.append("installed vision " + ("yes" if row["vision"] else "no"))
    if parts or row["warnings"]:
        print(f"  {name} · " + " · ".join(parts + row["warnings"]))
    for s in row["sessions"]:
        line = f"    {name} · {s['session']} · {s['model']} · {s['state']} · stage {s['stage']}"
        if s.get("vision"):
            line += " · vision"
        if "layers" in s:
            a, b = s["layers"]
            line += f" · layers {a}–{b - 1}"
        if "gpu_peak_bytes" in s:
            line += f" · {s['gpu_peak_bytes'] / GIB:.2f} GiB peak GPU"
        elif "allocated_bytes" in s:
            line += f" · {s['allocated_bytes'] / GIB:.2f} GiB GPU at load"
        print(line)


def watch(args, refresh):
    if args.offline:
        raise ValueError("Choose --watch or --offline")
    tty = sys.stdout.isatty() and not args.json and os.getenv("TERM") != "dumb"
    try:
        if tty:
            print("\033[?1049h\033[?25l", end="")
        while True:
            if tty:
                print("\033[H\033[2JYgaraty · workers · Ctrl-C to exit")
            refresh()
            sys.stdout.flush()
            time.sleep(3)
    except KeyboardInterrupt:
        return 0
    finally:
        if tty:
            print("\033[?25h\033[?1049l", end="", flush=True)
