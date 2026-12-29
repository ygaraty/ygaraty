"""Read-only checks for managed sessions and SSH workers."""

import json
import os
import platform
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ygaraty.cli import package_version
from . import daemon, dashboard, recovery, remotes

# Only these codes, never matching log lines, can enter a support report.
PATTERNS = {
    "port": r"address already in use|eaddrinuse|port .*already (?:used|in use)|cannot bind",
    "memory": r"out of (?:device |host |gpu )?memory|\boom\b|memoryerror|cannot allocate memory|insufficient (?:v?ram|memory)|memory pressure|exceeds .*memory",
    "storage": r"no space left|not enough disk|disk full|enospc",
    "drive": r"cache .*offline|volume .*not mounted|broken symlink",
    "ssh": r"broken pipe|connection (?:reset|refused|closed|timed out)|ssh .*disconnected|lost ssh|ssh reconnecting",
    "load": r"not a gguf|invalid gguf|failed to load|error loading|model .*not found|remote process exited|missing weights",
}
ERROR = re.compile(
    r"\b(?:\w*error|\w*exception|failed|failure|fatal|traceback|panic)\b|"
    + "|".join(PATTERNS.values()),
    re.I,
)
ACTIONS = {
    "port": "Port conflict. Check ygaraty ps and choose a free --port.",
    "memory": "Memory pressure. Free RAM or VRAM, reduce --context or --slots, or choose a smaller model.",
    "storage": "Low disk space. Free space on the affected workspace or model cache volume.",
    "drive": "Cache drive is offline. Reconnect it and check the cache symlink before downloading weights.",
    "ssh": "Check SSH connectivity and host trust. Restore the link before reconnecting.",
    "load": "Model loading failed. Check the model path, quantization and GGUF files on the worker.",
    "endpoint": "The ready session is not listening. Check its logs and restart if needed.",
    "failed": "Session exited. Review the error log before restarting.",
    "chat": "Chat files differ. A new remote coordinator uses local chat assets. Reload the tab after relaunch.",
    "tools": "Check GPU drivers and build tools on the remote host.",
    "probe": "Worker check failed. Verify SSH connectivity, host trust, Python and the remote Ygaraty installation.",
    "state": "Session state unavailable. Check ygaraty ps and the supervisor log.",
}


def is_error(line):
    return ERROR.search(line) is not None


def worker(name, profile=None):
    try:
        info = remotes.probe(profile or remotes.lookup(name))
        matches = dashboard.telemetry(info)
        codes = []
        issues = []
        update = f"Try ygaraty remote update {name} --dry-run."
        for command in ("run", "join"):
            try:
                remotes.check_runtime(info, command)
            except ValueError as exc:
                issues.append(f"{exc} {update}")
        version = info["version"].removeprefix("ygaraty ")
        differences = []
        if re.match(r"\d+\.\d+", version) and version != package_version():
            differences.append("CLI versions differ.")
        if matches.get("runtime_matches") is False:
            differences.append("Runtime files differ.")
        if differences:
            issues.append(" ".join([*differences, update]))
        if issues:
            codes.append("runtime")
        if matches.get("chat_matches") is False:
            codes.append("chat")
            issues.append(ACTIONS["chat"])
        if info.get("offline_cache"):
            codes.append("drive")
            issues.append(f"{remotes.cache_label(info)} · {ACTIONS['drive']}")
        free = info["free_bytes"]
        cache = info.get("cache_free_bytes", free)
        for label, size in (("Workspace", free), ("Cache", cache)):
            if size < 128 << 20:
                if "storage" not in codes:
                    codes.append("storage")
                issues.append(
                    f"{label} has less than 128 MiB free. {ACTIONS['storage']}"
                )
        if any(
            isinstance(info.get(k), (int, float)) and info[k] < 1
            for k in ("available_ram_gib", "available_gib")
        ):
            codes.append("memory")
            issues.append(ACTIONS["memory"])
        if not info["native"] and not info.get("deno"):
            codes.append("tools")
            issues.append(ACTIONS["tools"])
        return dict(
            info,
            **matches,
            remote=name,
            local_version=package_version(),
            codes=codes,
            issues=issues,
        )
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        # SSH stderr can include account names and private paths.
        code = (
            "ssh"
            if re.search(
                PATTERNS["ssh"] + "|timed out|unreachable", str(exc), re.I
            )
            else "probe"
        )
        return dict(remote=name, codes=[code], issues=[ACTIONS[code]])


def workers(names):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(worker, names))


def session(entry):
    codes = []
    try:
        row = daemon.current_session(entry)
    except (OSError, ValueError, TypeError):
        row = entry
        codes.append("state")
    state = row.get("state", "starting")
    if state == "failed":
        codes.append("failed")
    elif state == "reconnecting":
        codes.append("ssh")
    elif state == "ready" and row.get("host", "127.0.0.1") in (
        "localhost",
        "127.0.0.1",
        "0.0.0.0",
    ):
        try:
            with socket.create_connection(
                ("127.0.0.1", row["port"]), timeout=1
            ):
                pass
        except (OSError, KeyError, OverflowError, TypeError):
            codes.append("ssh" if row.get("remote") else "endpoint")
    # A session name can be reused. Ignore errors from previous launches.
    try:
        with Path(row["log_file"]).open("rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            stream.seek(max(row.get("log_offset", 0), end - 65536))
            log = stream.read(65536).decode(errors="replace")
        for code, pattern in PATTERNS.items():
            if code not in codes and re.search(pattern, log, re.I):
                codes.append(code)
    except (OSError, KeyError):
        pass
    sid = row["id"]
    issues = [ACTIONS[code] for code in codes]
    if "ssh" in codes and row.get("remote"):
        issues.append(f"Try ygaraty reconnect {sid}.")
    if codes:
        issues.append(f"Inspect ygaraty logs {sid} --errors.")
    return dict(session=sid, state=state, codes=codes, issues=issues)


def show_worker(report):
    print(f"Ygaraty Doctor · {report['remote']}")
    if "version" in report:
        print(
            f"  System   {report.get('system') or '?'} ({report.get('arch') or '?'})"
        )
        print(
            f"  Runtime  {report['version']} · local {report['local_version']} · Python {report.get('python', '?')}"
        )
        print(
            f"  Native   {report.get('backend', '?')} · {'ready' if report['native'] else 'unavailable'}"
        )
        print(f"  Deno     {report.get('deno') or 'not installed'}")
        memory = report.get("available_gib")
        suffix = (
            f" · ~{memory:.1f} GiB available" if memory is not None else ""
        )
        print(f"  GPU RAM  {report.get('gpu_gib') or '?'} GiB{suffix}")
        free = report["free_bytes"]
        print(f"  Disk     {free / 2**30:.1f} GiB free in workspace")
        print(
            f"  Cache    {report.get('cache_free_bytes', free) / 2**30:.1f} GiB free · {len(report.get('cached', []))} models"
        )
        if report.get("compact_qwen4"):
            print("  Qwen4    Compatible IQ2_S weights cached")
        if (
            not report["issues"]
            and report["native"]
            and report.get("recommended_model")
        ):
            print(
                f"  By RAM   ygaraty run {report['recommended_model']} --remote {report['remote']}"
            )
    for issue in report["issues"]:
        print(f"  Action   {issue}")


def doctor(args):
    if args.session:
        entry = recovery.resolve(daemon.load_sessions(), args.session)
        result = session(entry)
        reports = (
            workers(entry["remote"].split(",")) if entry.get("remote") else []
        )
        result["workers"] = reports
        if not args.json:
            print(f"Ygaraty Doctor · {result['session']} · {result['state']}")
            for issue in result["issues"]:
                print(f"  Action   {issue}")
    elif args.remote:
        result = worker(args.remote, remotes.lookup(args.remote))
        reports = [result]
    else:
        reports = workers(sorted(remotes.profiles()))
        result = dict(workers=reports)
        if not reports and not args.json:
            print("No SSH workers configured. Use ygaraty remote add.")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for report in reports:
            show_worker(report)
    return int(bool(result.get("issues")) or any(r["issues"] for r in reports))


def export_report(args):
    # Build a fresh allowlist. Never serialize a registry entry or probe payload.
    active = daemon.load_sessions()
    rows = {**daemon.failed_sessions(), **active}
    report = dict(
        version=package_version(),
        system=platform.system(),
        python=platform.python_version(),
        sessions=[],
    )
    for sid, entry in rows.items():
        check = session(entry)
        report["sessions"].append(
            dict(
                active=sid in active,
                remote=bool(entry.get("remote")),
                codes=check["codes"],
            )
        )
    if args.all:
        report["workers"] = [
            dict(codes=item["codes"])
            for item in workers(sorted(remotes.profiles()))
        ]
    path = args.export
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
    ) as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(f"Saved redacted diagnostics to {path}")
    return 0
