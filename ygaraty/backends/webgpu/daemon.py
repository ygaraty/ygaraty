"""Background service management: --bg launch, ps, stop, logs, and open."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path


def sessions_file() -> Path:
    env = os.environ.get("YGARATY_SESSIONS_FILE")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache" / "ygaraty" / "sessions.json").resolve()


def _is_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def load_sessions(prune: bool = True) -> dict[str, dict]:
    path = sessions_file()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
    except Exception:
        return {}
    if not prune:
        return data
    alive = {k: v for k, v in data.items() if _is_alive(v.get("pid", 0))}
    if len(alive) != len(data):
        save_sessions(alive)
    return alive


def save_sessions(data: dict[str, dict]) -> None:
    path = sessions_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def register_session(entry: dict) -> dict:
    data = load_sessions(prune=True)
    sid = entry["id"]
    data[sid] = entry
    save_sessions(data)
    return entry


def unregister_session(sid: str) -> None:
    data = load_sessions(prune=False)
    if sid in data:
        del data[sid]
        save_sessions(data)


def strip_bg_flags(argv: list[str]) -> list[str]:
    """Remove --bg / --daemon from an argv list and ensure --no-terminal-chat."""
    out = [a for a in argv if a not in ("--bg", "--daemon")]
    if "--no-terminal-chat" not in out:
        out.append("--no-terminal-chat")
    return out


def build_background_command(argv: list[str]) -> list[str]:
    """Build the detached child command, wrapping with caffeinate -is on macOS."""
    cmd = [sys.executable, "-m", "ygaraty.cli", *strip_bg_flags(argv)]
    if platform.system() == "Darwin" and shutil.which("caffeinate"):
        return ["caffeinate", "-is", *cmd]
    return cmd


def _extract_links(log_text: str) -> tuple[str | None, str | None]:
    chat_m = re.search(r"https?://[^\s]+/chat(?:#[^\s]+)?", log_text)
    api_m = re.search(r"https?://[^\s]+/v1\b", log_text)
    return (
        chat_m.group(0) if chat_m else None,
        api_m.group(0) if api_m else None,
    )


def start_background(argv: list[str], args) -> int:
    """Spawn a detached ygaraty run/launch session and record it in sessions.json."""
    model = (getattr(args, "model", None) or getattr(args, "model_pos", None) or "model").strip()
    port = getattr(args, "port", 8765)
    host = getattr(args, "host", "127.0.0.1")
    slug = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(model).name or model).strip(".") or "model"
    workspace = getattr(args, "workspace", None)
    if workspace is None:
        workers = getattr(args, "contributors", None) or 1
        workspace = Path(os.environ.get("YGARATY_WORKSPACE_ROOT", "runs")) / slug / f"{workers}-workers"
    workspace = Path(workspace).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    log_path = workspace / "ygaraty.log"

    cmd = build_background_command(argv)
    with open(log_path, "ab") as log_out:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    # Wait briefly for startup links or immediate crash
    chat_url = None
    api_url = None
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            raise ValueError(
                f"Background session exited early (code {proc.returncode}). Log ({log_path}):\n"
                + "\n".join(tail)
            )
        text = log_path.read_text(encoding="utf-8", errors="replace")
        chat_url, api_url = _extract_links(text)
        if chat_url or api_url:
            break
        time.sleep(0.25)

    scheme = "https" if (getattr(args, "lan", None) or getattr(args, "public", False)) else "http"
    base_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    default_api = f"{scheme}://{base_host}:{port}/v1"
    default_chat = f"{scheme}://{base_host}:{port}/chat"
    sid = f"{slug}-{port}"
    entry = register_session(
        dict(
            id=sid,
            pid=proc.pid,
            model=model,
            host=host,
            port=port,
            chat_url=chat_url or default_chat,
            api_url=api_url or default_api,
            workspace=str(workspace),
            log_file=str(log_path),
            started_at=int(time.time()),
        )
    )
    print(f"Started background session {entry['id']} (pid {entry['pid']})")
    print(f"  Web chat: {entry['chat_url']}")
    print(f"  OpenAI API: {entry['api_url']}")
    print(f"  Logs: {entry['log_file']}  (view: ygaraty logs {entry['id']})")
    print(f"  Stop: ygaraty stop {entry['id']}")
    return 0


def _resolve_target(sessions: dict[str, dict], target: str | None) -> dict:
    if not sessions:
        raise ValueError("No running background Ygaraty sessions (start one with --bg)")
    if target is None:
        if len(sessions) == 1:
            return next(iter(sessions.values()))
        ids = ", ".join(sorted(sessions))
        raise ValueError(f"Multiple sessions running ({ids}); pass a session ID")
    if target in sessions:
        return sessions[target]
    for entry in sessions.values():
        if str(entry.get("pid")) == target or str(entry.get("port")) == target:
            return entry
    ids = ", ".join(sorted(sessions))
    raise ValueError(f"Unknown session {target!r}. Running: {ids}")


def _fmt_uptime(started_at: int) -> str:
    sec = max(0, int(time.time()) - int(started_at or 0))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m {sec % 60}s"
    return f"{sec // 3600}h {(sec % 3600) // 60}m"


def add_parsers(commands):
    ps = commands.add_parser("ps", help="List running background Ygaraty sessions")
    ps.add_argument("--json", action="store_true", help="Output sessions as JSON")

    stop = commands.add_parser("stop", help="Stop a background Ygaraty session")
    stop.add_argument("target", nargs="?", help="Session ID, port, or PID (optional if only one is running)")
    stop.add_argument("--all", action="store_true", help="Stop all running background sessions")

    logs = commands.add_parser("logs", help="Show logs for a background Ygaraty session")
    logs.add_argument("target", nargs="?", help="Session ID, port, or PID")
    logs.add_argument("-n", "--lines", type=int, default=50, help="Number of trailing lines (default: 50)")
    logs.add_argument("-f", "--follow", action="store_true", help="Follow log output")

    op = commands.add_parser("open", help="Open a running background session's web chat in your browser")
    op.add_argument("target", nargs="?", help="Session ID, port, or PID")


def run_ps(args) -> int:
    sessions = load_sessions(prune=True)
    if getattr(args, "json", False):
        print(json.dumps(list(sessions.values()), indent=2))
        return 0
    if not sessions:
        print("No running background sessions. Start one with: ygaraty run MODEL --bg")
        return 0
    for entry in sessions.values():
        up = _fmt_uptime(entry.get("started_at", 0))
        print(
            f"{entry['id']}  pid={entry['pid']}  up={up}  model={entry['model']}\n"
            f"  chat: {entry['chat_url']}\n"
            f"  api:  {entry['api_url']}"
        )
    return 0


def _terminate_pid(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _is_alive(pid):
            return
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_stop(args) -> int:
    sessions = load_sessions(prune=True)
    if getattr(args, "all", False):
        if not sessions:
            print("No running background sessions.")
            return 0
        for sid, entry in list(sessions.items()):
            _terminate_pid(entry["pid"])
            unregister_session(sid)
            print(f"Stopped {sid} (pid {entry['pid']})")
        return 0
    entry = _resolve_target(sessions, getattr(args, "target", None))
    _terminate_pid(entry["pid"])
    unregister_session(entry["id"])
    print(f"Stopped {entry['id']} (pid {entry['pid']})")
    return 0


def run_logs(args) -> int:
    sessions = load_sessions(prune=True)
    entry = _resolve_target(sessions, getattr(args, "target", None))
    log_path = Path(entry["log_file"])
    if not log_path.is_file():
        raise ValueError(f"Log file not found: {log_path}")
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines[-max(1, args.lines):]:
        print(line)
    if getattr(args, "follow", False):
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                f.seek(0, os.SEEK_END)
                while _is_alive(entry["pid"]):
                    chunk = f.readline()
                    if chunk:
                        print(chunk, end="", flush=True)
                    else:
                        time.sleep(0.2)
        except KeyboardInterrupt:
            pass
    return 0


def run_open(args) -> int:
    sessions = load_sessions(prune=True)
    entry = _resolve_target(sessions, getattr(args, "target", None))
    url = entry["chat_url"]
    print(url)
    try:
        webbrowser.open(url)
    except webbrowser.Error:
        pass
    return 0
