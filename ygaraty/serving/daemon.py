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
import uuid
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit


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


def _identity(pid):
    """Match the detached process group leader and its original start time."""
    try:
        if os.getpgid(pid) != pid:
            return None
        return subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "lstart="], text=True,
            env=dict(os.environ, LC_ALL="C", TZ="UTC"), stderr=subprocess.DEVNULL,
        ).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def failed_file():
    path = sessions_file()
    return path.with_suffix(".failed.json")


def failed_sessions():
    try:
        return json.loads(failed_file().read_text())
    except FileNotFoundError:
        return {}


def record_failure(entry):
    # Keep the most recent attempt per ID, without old private URLs.
    failures = failed_sessions()
    row = current_session(entry)
    for field in ("state_file", "chat_url", "api_url"):
        row.pop(field, None)
    row.update(state="failed", ended_at=int(time.time()))
    failures[row["id"]] = row
    save_sessions(failures, failed_file())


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
    alive = {k: v for k, v in data.items() if _is_alive(v.get("pid", 0))
             and ("identity" not in v or v["identity"] == _identity(v["pid"]))}
    if len(alive) != len(data):
        for sid in data.keys() - alive.keys():
            from .history import finish

            finish(data[sid].get("history_id"), "unexpected_exit")
            record_failure(data[sid])
            _forget_state(data[sid])
        save_sessions(alive)
    return alive


def save_sessions(data: dict[str, dict], path=None) -> None:
    import tempfile

    path = path or sessions_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(data, out, indent=2, sort_keys=True)
        tmp = Path(out.name)
    tmp.replace(path)


def register_session(entry: dict) -> dict:
    data = load_sessions(prune=True)
    sid = entry["id"]
    failures = failed_sessions()
    if failures.pop(sid, None):
        save_sessions(failures, failed_file())
    data[sid] = entry
    save_sessions(data)
    return entry


def _forget_state(entry):
    path = Path(entry.get("state_file") or ".")
    if path.parent == sessions_file().parent and re.fullmatch(r"startup-[0-9a-f]{32}\.json", path.name):
        path.unlink(missing_ok=True)
        path.with_suffix('.reconnect').unlink(missing_ok=True)
        path.with_suffix('.progress').unlink(missing_ok=True)


def unregister_session(sid: str, reason="stopped") -> None:
    data = load_sessions(prune=False)
    if sid in data:
        from .history import finish

        finish(data[sid].get("history_id"), reason)
        _forget_state(data.pop(sid))
        save_sessions(data)


def strip_bg_flags(argv: list[str]) -> list[str]:
    """Remove --bg / --daemon from an argv list and ensure --no-terminal-chat."""
    out = [a for a in argv if a not in ("--bg", "--daemon")]
    if "--no-terminal-chat" not in out:
        out.append("--no-terminal-chat")
    return out


def build_background_command(argv: list[str]) -> list[str]:
    """Build the detached child command, wrapping with caffeinate -is on macOS."""
    cmd = [sys.executable, "-m", "ygaraty", *strip_bg_flags(argv)]
    if platform.system() == "Darwin" and shutil.which("caffeinate"):
        return ["caffeinate", "-is", *cmd]
    return cmd


def redact(text):
    """Also protect logs and registry entries written by older versions."""
    return re.sub(r"(?i)([#?&](?:key|owner)=|Bearer +)[^&\s]+", r"\1[redacted]", text)


def publish_state(args, links, state):
    """The child publishes actual endpoints independently of human progress output."""
    location = os.getenv("YGARATY_BACKGROUND_STATE")
    if not location:
        return
    path = Path(location)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(
        state=state, chat_url=(links.get("chat") or "").split("#")[0], api_url=links.get("api"),
        **({"stages": args.stages} if getattr(args, "stages", None) else {}),
        workspace=str(args.keys.parent), no_auth=getattr(args, "no_auth", False),
        model=args.model_id,
    )))
    tmp.chmod(0o600)
    tmp.replace(path)


def current_session(entry):
    if not entry.get("state_file"):
        return entry
    try:
        return entry | json.loads(Path(entry["state_file"]).read_text())
    except FileNotFoundError:
        return entry


def chat_link(entry):
    url = entry["chat_url"]
    if not url:
        raise ValueError("Server still starting. Check ygaraty logs and retry ygaraty open.")
    if entry.get("no_auth"):
        return url.split("#")[0]
    if "#key=" in url:  # Older session registry
        return url
    key = Path(entry["workspace"]) / "keys" / "owner.key"
    return url + "#" + urlencode({"key": key.read_text().strip()})


def start_background(argv: list[str], args, *, remote_job=None) -> int:
    """Spawn a detached ygaraty run/launch session and record it in sessions.json."""
    model = (getattr(args, "model", None) or getattr(args, "model_pos", None) or "model").strip()
    port = getattr(args, "port", 8765)
    host = getattr(args, "host", "127.0.0.1")
    slug = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(model).name or model).strip(".") or "model"
    workspace = getattr(args, "workspace", None)
    if workspace is None:
        workers = getattr(args, "contributors", None) or 1
        from .cli import default_workspace

        workspace = default_workspace(
            slug, workers, prepare=not (args.bundle or args.bundle_url)
        )
    workspace = Path(workspace).expanduser().resolve()
    if any(Path(row["workspace"]).resolve() == workspace
           for row in load_sessions().values() if row.get("workspace")):
        raise ValueError("Workspace already in use. Choose another --workspace.")
    workspace.mkdir(parents=True, exist_ok=True)
    log_path = workspace / "ygaraty.log"

    from .recovery import recipe

    remote = getattr(args, "remote", None)
    name = getattr(args, "name", None)
    sid = name or f"{slug}-{port}"
    # Pin automatic choices for the child process and for restart.
    if not any(a.split("=")[0] == "--port" for a in argv):
        argv = [*argv, "--port", str(port)]
    if not remote_job and not any(a.split("=")[0] == "--workspace" for a in argv):
        argv = [*argv, "--workspace", str(workspace)]
    restart = recipe(argv, remote_job)
    if restart and argv[0] == "run":
        from .profiles import settings

        restart["settings"] = settings(args)
    metadata = dict(
        id=sid, name=name, model=model, host=host, port=port, restart=restart,
        estimated_bytes=getattr(args, "estimate", None),
        remote=",".join(remote) if isinstance(remote, list) else remote,
        coordinator=getattr(args, "coordinator", None) or "local",
        workspace=str(workspace), log_file=str(log_path), started_at=int(time.time()),
    )
    if sid in load_sessions():
        raise ValueError(f"Session {sid} already exists. Choose another name.")
    cmd = build_background_command(argv)
    state_file = sessions_file().parent / f"startup-{uuid.uuid4().hex}.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, YGARATY_BACKGROUND_STATE=str(state_file))
    from . import history

    run_id = uuid.uuid4().hex[:12]
    env["YGARATY_RUN_ID"] = run_id
    if remote_job:
        env["YGARATY_REMOTE_JOB"] = json.dumps(remote_job)
    with open(log_path, "ab") as log_out:
        offset = log_out.tell()
        metadata["log_offset"] = offset
        os.fchmod(log_out.fileno(), 0o600)
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=log_out, stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    metadata["history_id"] = history.begin(args, proc.pid, run_id)
    # A slow download is normal. Return control while the child reports progress.
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    else:
        with log_path.open("rb") as log:
            log.seek(offset)
            tail = log.read().decode(errors="replace").splitlines()[-15:]
        history.finish(metadata["history_id"], "failed")
        record_failure(dict(metadata, pid=proc.pid, state_file=str(state_file)))
        state_file.unlink(missing_ok=True)
        state_file.with_suffix(".progress").unlink(missing_ok=True)
        raise ValueError(f"Background session exited early (code {proc.returncode}). "
                         f"Log ({log_path}):\n" + redact("\n".join(tail)))
    identity = _identity(proc.pid)
    if remote_job and not identity:
        history.finish(metadata["history_id"], "failed")
        proc.terminate()
        raise ValueError("Cannot verify remote supervisor identity")
    entry = register_session(dict(
        metadata, pid=proc.pid,
        **({"identity": identity} if identity else {}),
        state_file=str(state_file), state="starting", chat_url=None, api_url=None,
    ))
    from .launch_screen import background_summary

    args.started_entry = entry
    background_summary(entry, open_chat=getattr(args, "open_chat", False), args=args)
    return 0


def _resolve_target(sessions: dict[str, dict], target: str | None) -> dict:
    if not sessions:
        raise ValueError("No running background Ygaraty sessions (start one with --bg)")
    if target is None:
        if len(sessions) == 1:
            return next(iter(sessions.values()))
        if sys.stdin.isatty() and sys.stderr.isatty() and sys.stdout.isatty():
            rows = list(sessions.values())
            for index, row in enumerate(rows, 1):
                current = current_session(row)
                state = current.get("state", "running")
                model = Path(current.get("model") or "unknown").name
                print(f"  {index}. {row['id']}  ·  {model}  ·  {row.get('remote') or 'local'}"
                      f"  ·  port {row.get('port', '–')}  ·  {state}", file=sys.stderr)
            print("Choose a session number (Enter to cancel): ", end="", file=sys.stderr, flush=True)
            value = sys.stdin.readline().strip()
            if value.isdecimal() and 1 <= int(value) <= len(rows):
                return rows[int(value) - 1]
            raise ValueError("No session selected.")
        ids = ", ".join(sorted(sessions))
        raise ValueError(f"Multiple sessions running ({ids}); pass a session ID")
    if target in sessions:
        return sessions[target]
    for entry in sessions.values():
        if str(entry.get("pid")) == target or str(entry.get("port")) == target:
            return entry
    matches = [
        row for row in sessions.values()
        if target in (row.get("model"), current_session(row).get("model"))
        or (target == "qwen4" and row.get("model") == "qwen4-35b-a3b")
    ]
    if len(matches) == 1:
        return matches[0]
    if matches:
        ids = ", ".join(sorted(row["id"] for row in matches))
        raise ValueError(f"Multiple sessions for {target!r} ({ids}). Choose a port or session ID.")
    ids = ", ".join(sorted(sessions))
    raise ValueError(f"Unknown session {target!r}. Running: {ids}. Check ygaraty ps --failed for earlier exits.")


def _fmt_uptime(started_at: int) -> str:
    if not started_at:
        return "–"
    sec = max(0, int(time.time()) - int(started_at))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m {sec % 60}s"
    return f"{sec // 3600}h {(sec % 3600) // 60}m"


def add_parsers(commands):
    api = commands.add_parser("api", help="Show the API base URL, model and authentication mode")
    api.add_argument("target", nargs="?", help="Session ID, unique model name, port, or PID")
    mode = api.add_mutually_exclusive_group()
    mode.add_argument("--copy-key", action="store_true", help="Copy the owner key to the clipboard")
    mode.add_argument("--copy-url", action="store_true", help="Copy the API base URL")
    mode.add_argument("--show-key", action="store_true", help="Print only the private owner key to stdout")

    ps = commands.add_parser("ps", help="List running background Ygaraty sessions")
    ps.add_argument("--json", action="store_true", help="Output sessions as JSON")

    ps.add_argument("--watch", "-w", action="store_true",
                    help="Refresh every two seconds until Ctrl-C. With --json, emit one array per line.")
    ps.add_argument("--failed", action="store_true", help="Show failed sessions and their logs")
    for name in ("restart", "reconnect"):
        action = commands.add_parser(name, help="Restart a managed session" if name == "restart"
                                     else "Recover an SSH session")
        target = action.add_mutually_exclusive_group()
        target.add_argument("target", nargs="?", help="Session ID, unique model name, port, or PID")
        if name == "restart":
            target.add_argument("--all", action="store_true", help="Restart all running sessions")

    stop = commands.add_parser("stop", help="Stop a background Ygaraty session")
    stop.add_argument("target", nargs="?", help="Session ID, unique model name, port, or PID (optional if only one is running)")
    stop.add_argument("--all", action="store_true", help="Stop all running background sessions")

    logs = commands.add_parser("logs", help="Show logs for a background Ygaraty session")
    logs.add_argument("target", nargs="?", help="Session ID, unique model name, port, or PID")
    logs.add_argument("-n", "--lines", type=int, default=50, help="Number of trailing lines (default: 50)")
    logs.add_argument("--errors", action="store_true", help="Only show error lines, counting matches before applying --lines")
    logs.add_argument("-f", "--follow", action="store_true", help="Follow log output")

    op = commands.add_parser("open", help="Open a running background session's web chat in your browser")
    op.add_argument("target", nargs="?", help="Session ID, unique model name, port, or PID")
    mode = op.add_mutually_exclusive_group()
    mode.add_argument("--with", dest="peer", metavar="TARGET",
                      help="Authorize this local chat tab to use a second trusted session")
    mode.add_argument(
        "--copy", action="store_true",
        help="Copy the chat link (including the private key when enabled) without opening a browser",
    )


def run_ps(args) -> int:
    if not getattr(args, "watch", False):
        return _print_sessions(args)
    seen = set()
    tty = sys.stdout.isatty() and not args.json and os.getenv("TERM") != "dumb"
    try:
        if tty:
            print("\033[?1049h\033[?25l", end="")
        while True:
            if tty:
                print("\033[H\033[2JYgaraty · refresh 2s · Ctrl-C to exit\n")
            _print_sessions(args, seen)
            sys.stdout.flush()
            time.sleep(2)
    except KeyboardInterrupt:
        return 0
    finally:
        if tty:
            print("\033[?25h\033[?1049l", end="", flush=True)


def _print_sessions(args, seen=None):
    sessions = load_sessions(prune=True)
    if getattr(args, "failed", False):
        sessions = failed_sessions()
    elif seen is not None:
        seen.update(sessions)
        sessions.update({sid: row for sid, row in failed_sessions().items()
                         if sid in seen and sid not in sessions})
    for sid, entry in sessions.items():
        row = current_session(entry).copy()
        row.pop("restart", None)
        row["chat_url"] = (row.get("chat_url") or "").split("#")[0]
        sessions[sid] = row
    if getattr(args, "json", False):
        indent = None if getattr(args, "watch", False) else 2
        print(json.dumps(list(sessions.values()), indent=indent))
        return 0
    if getattr(args, "failed", False):
        for sid, entry in sessions.items():
            print(f"{sid} · failed · {entry['log_file']} · ygaraty logs {sid}")
        if not sessions:
            print("No failed sessions.")
        return 0
    if not sessions:
        print("No running background sessions. Start one with: ygaraty run MODEL --bg")
        if failed_sessions():
            print("See recent failures with ygaraty ps --failed.")
        return 0
    rows = [("SESSION", "MODEL", "STATE", "PORT", "PID", "WORKER", "UP")]
    failed = []
    for entry in sessions.values():
        if entry.get("state") == "failed":
            failed.append(entry["id"])
            rows.append((entry["id"], Path(entry.get("model") or "–").name, "failed", str(entry["port"]), "–",
                         entry.get("remote") or "local", "–"))
            continue
        rows.append((
            entry["id"], Path(entry.get("model") or "–").name, entry.get("state", "running"), str(entry["port"]),
            str(entry["pid"]), entry.get("remote") or "local", _fmt_uptime(entry.get("started_at", 0)),
        ))
    from .launch_screen import Style

    style = Style(sys.stdout)
    widths = [max(map(len, column)) for column in zip(*rows)]
    if seen is not None:
        widths[2] = max(widths[2], len("reconnecting"))
    colors = {"ready": "32", "loading": "33", "starting": "33",
              "preparing": "33", "reconnecting": "36", "failed": "31",
              "unavailable": "31"}
    for row in rows:
        cells = [v.ljust(n) for v, n in zip(row, widths)]
        if row[2] in colors:
            cells[2] = style(cells[2], colors[row[2]])
        print("  ".join(cells).rstrip())
    for row in sessions.values():
        for stage in row.get("stages", []):
            if stage.get("state", "").startswith("download "):
                print(f"  {row['id']} · {stage['name']} · {stage['state']}")
    for sid in failed:
        print(f"  Inspect with ygaraty logs {sid}")
    return 0


def _terminate_pid(pid: int, identity=None) -> None:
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
    if identity and identity != _identity(pid):
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _stop_entry(entry):
    if "identity" in entry:
        if not entry["identity"] or entry["identity"] != _identity(entry["pid"]):
            raise ValueError("Supervisor changed. Refusing to stop another process.")
        if entry.get("remote") and entry.get("history_id"):
            from . import dashboard, history

            # Capture short turns completed between the supervisor's polls.
            dashboard.workers(current_session(entry), history.Monitor(run_id=entry["history_id"]))
        return _terminate_pid(entry["pid"], entry["identity"])
    return _terminate_pid(entry["pid"])


def run_stop(args) -> int:
    sessions = load_sessions(prune=True)
    if getattr(args, "all", False):
        if not sessions:
            print("No running background sessions.")
            return 0
        for sid, entry in list(sessions.items()):
            _stop_entry(entry)
            unregister_session(sid)
            print(f"Stopped {sid} (pid {entry['pid']})")
        return 0
    entry = _resolve_target(sessions, getattr(args, "target", None))
    _stop_entry(entry)
    unregister_session(entry["id"])
    print(f"Stopped {entry['id']} (pid {entry['pid']})")
    return 0


def run_logs(args) -> int:
    sessions = load_sessions(prune=True)
    from .recovery import resolve

    entry = resolve(sessions, getattr(args, "target", None))
    log_path = Path(entry["log_file"])
    if not log_path.is_file():
        raise ValueError(f"Log file not found: {log_path}")
    from collections import deque

    if args.lines < 0:
        raise ValueError("--lines must be zero or greater")
    from .health import is_error

    errors = getattr(args, "errors", False)
    follow = getattr(args, "follow", False) and entry["id"] in sessions
    try:
        with log_path.open(encoding="utf-8", errors="replace") as stream:
            # One file handle prevents losing output between tail and follow.
            tail = deque(maxlen=args.lines)
            pending = ""
            if args.lines:
                for line in stream:
                    if follow and not line.endswith("\n"):
                        pending = line
                        if not errors and len(tail) == args.lines:
                            tail.popleft()
                    elif not errors or is_error(line):
                        tail.append(line)
            else:
                stream.seek(0, os.SEEK_END)
            for line in tail:
                print(redact(line.rstrip("\n")), flush=follow)
            while follow:
                line = stream.readline()
                if line:
                    pending += line
                    if pending.endswith("\n"):
                        if not errors or is_error(pending):
                            print(redact(pending), end="", flush=True)
                        pending = ""
                    continue
                if not _is_alive(entry["pid"]) or (
                    entry.get("identity") and entry["identity"] != _identity(entry["pid"])
                ):
                    # Drain any final writes made between EOF and process exit.
                    for line in (pending + stream.read()).splitlines(keepends=True):
                        if not errors or is_error(line):
                            print(redact(line), end="", flush=True)
                    break
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    return 0


def copy_chat_link(url):
    copy_to_clipboard(url, "Use Settings → Connection and API key → Copy private link in chat.")


def copy_to_clipboard(value, hint):
    """Keep the private fragment out of terminal output and process arguments."""
    system = platform.system()
    if system == "Darwin":
        commands = [["pbcopy"]]
    elif system == "Windows":
        commands = [["clip.exe"]]
    else:
        commands = []
        if os.environ.get("WAYLAND_DISPLAY"):
            commands.append(["wl-copy"])
        if os.environ.get("DISPLAY"):
            commands.extend([["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]])
    for command in commands:
        executable = shutil.which(command[0])
        if not executable:
            continue
        try:
            subprocess.run(
                [executable, *command[1:]], input=value, text=True, check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
            )
            return
        except (OSError, subprocess.SubprocessError):
            continue
    if system == "Linux":
        hint += " For CLI copying, install wl-clipboard, xclip or xsel in a desktop session."
    raise ValueError(f"Clipboard unavailable. {hint}")


def api_model(row):
    # Older remote supervisors publish the launch alias instead of the API ID.
    model = row["model"]
    return "qwen4" if model == "qwen4-35b-a3b" else model


def run_api(args):
    row = current_session(_resolve_target(load_sessions(), args.target))
    sid = row["id"]
    url = row.get("api_url")
    if not url or row.get("state") in {"failed", "reconnecting"}:
        raise ValueError(f"API unavailable. Check ygaraty status {sid}.")
    if args.copy_url:
        copy_to_clipboard(url, f"Run ygaraty api {sid} to view the URL.")
        print(f"API URL copied for {sid}.")
    elif args.copy_key or args.show_key:
        if row.get("no_auth"):
            raise ValueError(f"{sid} runs without authentication. No API key is required.")
        fragment = urlsplit(row.get("chat_url") or "").fragment
        key = parse_qs(fragment).get("key", [""])[0]
        if not key:
            try:
                key = (Path(row["workspace"]) / "keys" / "owner.key").read_text().strip()
            except (OSError, KeyError):
                raise ValueError(f"Owner key unavailable. Check ygaraty status {sid}.") from None
        if not key:
            raise ValueError(f"Empty owner key for {sid}.")
        if args.show_key:
            print(key)
        else:
            copy_to_clipboard(key, "Copy the key from chat settings.")
            print(f"API key copied for {sid}.")
    else:
        print(f"Base URL  {url}")
        print(f"Model     {api_model(row)}")
        print(f"State     {row.get('state', 'running')}")
        if row.get("no_auth"):
            print("API key   Not required")
        else:
            print(f"API key   ********  (ygaraty api {sid} --copy-key)")
    return 0


def local_chat(row):
    """Only let explicitly selected authenticated loopback chats share a tab."""
    from urllib.parse import urlsplit
    from ygaraty.backends.webgpu.browser_assets import CHAT_ORIGIN

    url = (row.get("chat_url") or "").split("#")[0]
    return (isinstance(row.get("port"), int) and 0 < row["port"] <= 65535
            and not row.get("no_auth") and row.get("state") == "ready"
            and re.fullmatch(CHAT_ORIGIN + "/chat", url)
            and urlsplit(url).netloc.endswith(f":{row['port']}"))


def local_sessions(host, client):
    """List managed peers by model and port only on the owning local server."""
    if client not in ("127.0.0.1", "::1") or not re.fullmatch(
        r"(?:localhost|127\.0\.0\.1|\[::1\]):\d+", host or ""
    ):
        return []
    state = os.getenv("YGARATY_BACKGROUND_STATE") or os.getenv("YGARATY_DISCOVERY_STATE")
    if not state:
        return []
    sessions = load_sessions(prune=False)
    port = int(host.rsplit(":", 1)[1])
    if not any(row.get("state_file") == state and row.get("port") == port
               for row in sessions.values()):
        return []
    result = []
    for entry in sessions.values():
        if entry.get("port") == port or not _is_alive(entry.get("pid")):
            continue
        if "identity" in entry and entry["identity"] != _identity(entry["pid"]):
            continue
        try:
            row = current_session(entry)
        except (OSError, ValueError):
            continue
        if local_chat(row) and row.get("model"):
            result.append(dict(port=row["port"], model=Path(row["model"]).name))
    return result


def run_open(args) -> int:
    from .recovery import resolve

    sessions = load_sessions(prune=True)
    entry = resolve(sessions, getattr(args, "target", None))
    current = current_session(entry)
    if current.get("state") == "failed":
        raise ValueError(f"{entry['id']} failed. Run ygaraty logs {entry['id']} to inspect the failure.")
    if current.get("state") == "reconnecting" and not getattr(args, "copy", False):
        raise ValueError(f"SSH reconnecting. Check ygaraty status {entry['id']} before opening chat.")
    url = chat_link(current)
    if getattr(args, "peer", None):
        peer = current_session(_resolve_target(sessions, args.peer))
        if (not local_chat(current) or not local_chat(peer)
                or current["port"] == peer["port"]):
            raise ValueError("Choose two distinct, ready, authenticated loopback sessions from ygaraty ps.")
        url += "&" + urlencode({"peer": chat_link(peer)})
    if getattr(args, "copy", False):
        copy_chat_link(url)
        label = "Chat link" if current.get("no_auth") else "Private chat link"
        print(f"{label} copied for {entry['id']}.")
        return 0
    print(url.split("#")[0])
    try:
        opened = webbrowser.open(url)
    except webbrowser.Error:
        opened = False
    if not opened:
        raise ValueError(f"Browser unavailable. Run ygaraty open {entry['id']} --copy to copy the link.")
    return 0
