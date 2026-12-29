"""Session selection, resource checks and readiness for ygaraty run and switch."""

import copy
import errno
import json
import os
import re
import socket
import time
from contextlib import contextmanager
from pathlib import Path

from . import daemon, diagnostics, launch, remotes
from ygaraty.backends.progress import run_progress, stage


@contextmanager
def launch_lock():
    """Serialize automatic port selection through supervisor registration."""
    path = daemon.sessions_file().with_suffix(".launch.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "posix":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        yield


def choose_port(host, port, sessions, explicit):
    if not 1 <= port <= 65535:
        raise ValueError("Choose a port between 1 and 65535.")
    used = {row["port"] for row in sessions.values()}
    for candidate in range(
        port, port + 1 if explicit else min(port + 1000, 65536)
    ):
        if candidate in used:
            continue
        with socket.socket(
            socket.AF_INET6 if ":" in host else socket.AF_INET
        ) as test:
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                test.bind((host, candidate))
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                continue
        return candidate
    if explicit:
        raise ValueError(
            f"Port {port} is already in use. Omit --port or choose another port."
        )
    raise ValueError("No free port found. Choose an available --port.")


def limits(args):
    if args.model.lower() in remotes.QWEN4_NAMES:
        return (
            args.context or 32768,
            args.generate if args.generate is not None else 2048,
        )
    default = 512 if args.model.lower() == "inkling-2-mini" else 128
    return (
        args.context or 4096,
        args.generate if args.generate is not None else default,
    )


def generation_workspace(args, path):
    """Keep earlier runs intact when the context or output limit changes."""
    receipt = path / "bootstrap.json"
    if not receipt.is_file() or receipt.stat().st_size > 16384:
        return path
    data = json.loads(receipt.read_text())
    saved = data.get("recipe") if isinstance(data, dict) else None
    if not isinstance(saved, dict) or not {"context", "generate"} <= saved.keys():
        # Leave unrelated or incomplete workspaces to Bootstrap's checks.
        return path
    context, tokens = limits(args)
    if (saved["context"], saved["generate"]) == (context, tokens):
        return path
    if args.workspace:
        raise ValueError(
            "Workspace uses different generation settings. Choose another --workspace."
        )
    return path.with_name(f"{path.name}-{context}-{tokens}")


def local_workspace(args, sessions):
    from .cli import default_workspace

    used = {
        Path(s["workspace"]).resolve()
        for s in sessions.values()
        if s.get("workspace")
    }
    if args.workspace:
        path = args.workspace.expanduser().resolve()
    else:
        path = default_workspace(
            args.model,
            args.contributors,
            prepare=not (args.bundle or args.bundle_url),
        ).resolve()
        if path in used or args.name or args.port != 8765:
            path = path.with_name(f"{path.name}-{args.name or args.port}")
    if not (args.bundle or args.bundle_url):
        path = generation_workspace(args, path)
    if path in used:
        raise ValueError(
            "Workspace already in use. Choose another --workspace."
        )
    return path


def check_capacity(args, worker, required, available):
    """Live free memory already excludes allocations of resident models."""
    peers = getattr(args, "peers", {}).get(worker, [])
    if not peers:
        return
    if worker in getattr(args, "releasing", ()):
        return
    if available is not None:
        reserved = getattr(args, "starting_bytes", {}).get(worker, 0)
        available = max(0, available - reserved / 2**30)
    prefix = f"{worker} also runs {', '.join(peers)}."
    if available is None or not required:
        print(f"  {prefix} Memory headroom is unknown.", flush=True)
    elif required > available * 2**30:
        raise ValueError(
            f"{prefix} Need about {required / 2**30:.2f} GiB, {available:.2f} GiB available. "
            "Reduce context or stop a session with ygaraty stop TARGET."
        )


def local_plan(args, switching):
    from .preview import plan

    if args.peers.get("local") or switching or args.wait:
        data = plan(args)
        if switching:
            for note in data["notes"]:
                if note.startswith(
                    ("Insufficient", "Estimated worker RAM exceeds")
                ):
                    raise ValueError(note)
        args.estimate = data.get("estimated_ram_bytes")
        args.planned_quant = data.get("quant")
        check_capacity(
            args, "local", args.estimate, diagnostics._available_ram_gib()
        )
    elif not (args.bundle or args.bundle_url or args.checkpoint):
        from . import model_registry
        from ygaraty.backends.webgpu import catalog

        record = model_registry.load().models.get(args.model.lower())
        if record and record.hf and args.quant in (None, record.hf.quant):
            args.planned_quant = record.hf.quant
            args.estimate = catalog.estimate(
                record, None, args.context, args.slots
            )["estimated_ram_bytes"]


def wait_ready(entry, timeout, started):
    """Read only this launch's state file, even if its port gets reused."""
    sid = entry["id"]
    deadline = time.monotonic() + timeout
    with run_progress(sid):
        last = None
        while True:
            row = daemon.current_session(entry)
            state = row["state"]
            if (
                state == "failed"
                or not daemon._is_alive(entry["pid"])
                or entry.get("identity")
                and daemon._identity(entry["pid"]) != entry["identity"]
            ):
                raise ValueError(
                    f"{sid} exited during startup. Check ygaraty logs {sid}."
                )
            if state == "ready" and row.get("warmed") is not False:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{sid} still {state} after {timeout}s. The session remains in the background. "
                    f"Check ygaraty status {sid} or run ygaraty stop {sid}."
                )
            detail = " · ".join(
                f"{s['name']} {s['state']}" for s in row.get("stages", [])
            )
            if (
                not detail
                and state in ("starting", "loading")
                and entry.get("state_file")
            ):
                try:
                    detail = (
                        Path(entry["state_file"])
                        .with_suffix(".progress")
                        .read_text()
                    )
                except OSError:
                    pass
            label = detail or ("warming up" if state == "ready" else state)
            if label != last:
                stage("Progress", label, download=True)
                last = label
            time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    print(
        f"  ✓ Ready in {time.monotonic() - started:.1f}s · {sid} · port {entry['port']}"
    )


def free_memory(worker):
    if worker == "local":
        return diagnostics._available_ram_gib()
    report = remotes.probe(remotes.lookup(worker))
    if (
        report.get("shared_gib", 0)
        and report.get("shared_free_gib") is not None
    ):
        return report["shared_free_gib"]
    return report.get("available_gib")


def wait_release(before, timeout):
    deadline = time.monotonic() + min(timeout, 60)
    pending = set(before)
    while pending:
        for worker in list(pending):
            free = free_memory(worker)
            if free is None or free >= before[worker] + 0.1:
                pending.remove(worker)
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise ValueError(
                f"Memory still busy on {', '.join(sorted(pending))}. Check ygaraty ps."
            )
        time.sleep(1)


def workers(row):
    return (row.get("remote") or "local").split(",")


def replace(args, argv, old):
    """Check the new configuration while the original is still recoverable."""
    from . import recovery

    if not old.get("restart") or not old.get("identity"):
        raise ValueError(
            "Cannot safely restart this session. Start the new model on a separate port."
        )
    if args.remote:
        preview = copy.deepcopy(args)
        preview.preflight = True
        remotes.start(argv, preview)
        args.approved_cache = getattr(preview, "approved_cache", None)
    common = set(workers(old)).intersection(args.remote or ["local"])
    before = {
        name: free
        for name in common
        if (free := free_memory(name)) is not None
    }
    if not args.remote and args.estimate and "local" in before:
        # A small old model may release less than the sampling noise.
        # If both already fit there is no need to wait for a measurable rise.
        if args.estimate <= before["local"] * 2**30:
            before.pop("local")
    backup = dict(old, id=old["id"] + "-previous")
    if backup["id"] in daemon.load_sessions() or backup["id"] == args.name:
        raise ValueError(f"Recovery name {backup['id']} is already in use.")
    if not recovery.recipe(argv, None):
        raise ValueError(
            "Cannot save this replacement securely. Start it on a separate port."
        )
    print(
        f"  Switching {old['id']} to {args.model} on port {args.port}",
        flush=True,
    )
    daemon._stop_entry(old)
    daemon.record_failure(backup)
    daemon.unregister_session(old["id"], "switched")
    args.backup = backup["id"]
    if before:
        with run_progress("worker memory"):
            wait_release(before, args.timeout)
    choose_port(args.host, args.port, {}, True)


def prepare(argv, args, explicit, switching, target):
    if (
        args.model.lower() in remotes.QWEN4_NAMES
        and len(args.remote or []) < 2
    ):
        if args.slots not in (1, 2, 4) or (
            args.context is not None and not 2048 <= args.context <= 131072
        ):
            raise ValueError(
                "Qwen4 needs 1, 2 or 4 slots and 2048–131072 context tokens."
            )
    if not args.bundle and not args.bundle_url and len(args.remote or []) < 2:
        args.planned_context, args.planned_tokens = limits(args)
        if args.planned_tokens < 1 or (
            args.model.lower() not in remotes.QWEN4_NAMES
            and args.planned_tokens >= args.planned_context
        ):
            raise ValueError("Require 0 < --generate < --context")
    sessions = daemon.load_sessions()
    old = daemon._resolve_target(sessions, target) if switching else None
    if old:
        if explicit and args.port != old["port"]:
            raise ValueError("Switch reuses the selected port. Omit --port.")
        args.port = old["port"]
        args.name = args.name or old.get("name")
        sessions = {k: v for k, v in sessions.items() if k != old["id"]}
    else:
        args.port = choose_port(args.host, args.port, sessions, explicit)
    if args.name:
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,62}", args.name):
            raise ValueError(
                "Use a session name starting with a letter, then letters, digits, _ or - (max 63)."
            )
        if args.name in sessions:
            raise ValueError(
                f"Session {args.name} already exists. Use another --name."
            )
    args.peers = {}
    args.starting_bytes = {}
    args.releasing = workers(old) if old else []
    for sid, row in sessions.items():
        for worker in workers(row):
            args.peers.setdefault(worker, []).append(sid)
            if daemon.current_session(row).get("state") == "starting":
                pending = row.get("estimated_bytes") or 0
                args.starting_bytes[worker] = (
                    args.starting_bytes.get(worker, 0) + pending
                )
    if not args.remote:
        args.workspace = local_workspace(args, sessions)
        local_plan(args, switching)
    if old:
        if (
            args.name
            and "--name" not in argv
            and not any(a.startswith("--name=") for a in argv)
        ):
            argv = [*argv, "--name", args.name]
        replace(args, argv, old)
        args.releasing = []
        if not args.remote:
            check_capacity(
                args, "local", args.estimate, diagnostics._available_ram_gib()
            )
    if args.remote:
        return remotes.start(argv, args)
    return daemon.start_background(argv, args)


def chat_with_worker(entry, no_status_bar):
    """Attach the caller's terminal, leaving SSH ownership with the supervisor."""
    import asyncio

    from .terminal_chat import Target, terminal_chat

    sid = entry["id"]
    try:
        target = Target.from_entry(entry)
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(
            f"Cannot attach terminal chat to {sid}. Check ygaraty status {sid} "
            f"or run ygaraty stop {sid}."
        ) from error
    print(f"  {target.model} · /help · /quit stops {sid} · Ctrl-D detaches")
    try:
        result = asyncio.run(
            terminal_chat(
                target.base,
                target.key,
                opener=target.opener,
                model=target.model,
                context=target.context,
                links=target.links,
                status_bar=False if no_status_bar else None,
            )
        )
    except KeyboardInterrupt:
        result = "quit"
    if result == "quit":
        # A concurrent restart or switch can reuse the same name and port.
        with launch_lock():
            current = daemon.load_sessions().get(sid)
            if current and all(
                current.get(k) == entry.get(k)
                for k in ("pid", "identity", "state_file")
            ):
                daemon._stop_entry(entry)
                daemon.unregister_session(sid)
                print(f"Stopped {sid}.")
    else:
        print(f"  Stop with ygaraty stop {sid}.")
    return 0


def run(argv, args, explicit, switching, target):
    if args.terminal_chat:
        if not args.remote:
            raise ValueError("Local runs already open terminal chat. Omit --terminal-chat or specify --remote NAME.")
        if args.bg or args.open_chat or args.no_terminal_chat or args.prepare_only:
            raise ValueError(
                "--terminal-chat cannot be combined with --bg, --open-chat, "
                "--no-terminal-chat or --prepare-only."
            )
        # The prompt belongs only to this caller, never the child or restart recipe.
        argv = [arg for arg in argv if arg != "--terminal-chat"]
        args.wait = True
    if args.name is not None and not args.name:
        raise ValueError("Choose a non-empty --name.")
    if args.timeout <= 0:
        raise ValueError("--timeout must be a positive number of seconds.")
    if switching and (
        args.context is not None
        and args.context < 1
        or not 1 <= args.slots <= 16
    ):
        raise ValueError("Choose a positive context and 1–16 chat slots.")
    if switching and (args.dry_run or args.prepare_only or args.json):
        raise ValueError("Use run --dry-run to preview a replacement.")
    if not args.remote and (args.remote_model or args.coordinator == "remote"):
        raise ValueError("Select an SSH worker with --remote NAME")
    if args.dry_run:
        return remotes.start(argv, args) if args.remote else launch.run(args)
    if args.remote and os.getenv("YGARATY_REMOTE_JOB"):
        return remotes.start(argv, args)
    if not args.model:
        launch.require_model_and_workers(args, "contributors")
    if args.prepare_only and (args.wait or args.name or args.bg):
        raise ValueError("--prepare-only cannot start a background session.")
    if not args.remote and not (
        switching or args.wait or args.name or args.bg
    ):
        if not args.prepare_only:
            sessions = daemon.load_sessions()
            args.port = choose_port(args.host, args.port, sessions, explicit)
            if sessions:
                args.workspace = local_workspace(args, sessions)
                args.peers = {
                    "local": [
                        k for k, v in sessions.items() if not v.get("remote")
                    ]
                }
                local_plan(args, False)
        return launch.run(args)
    if args.json:
        raise ValueError("Use --dry-run with --json.")
    from ygaraty.backends.progress import interactive

    args.wait = args.wait or switching or bool(
        args.remote and not args.bg and interactive()
    )
    args.bg = True
    if switching:
        argv = [*argv, "--bg"]
    started = time.monotonic()
    try:
        with launch_lock():
            result = prepare(argv, args, explicit, switching, target)
        if args.wait and result == 0:
            wait_ready(args.started_entry, args.timeout, started)
    except (ValueError, OSError, KeyboardInterrupt) as error:
        running = getattr(args, "started_entry", None)
        if isinstance(error, KeyboardInterrupt) and running and not switching:
            print(f"Stopped waiting. Check ygaraty status {running['id']}.")
            return 130
        if getattr(args, "backup", None):
            stop = ""
            if running and daemon._is_alive(running["pid"]):
                stop = f" Stop the replacement with ygaraty stop {running['id']} first."
            raise ValueError(
                f"{error}{stop} Recover with ygaraty restart {args.backup}."
            ) from error
        raise
    if getattr(args, "backup", None):
        with launch_lock():
            failures = daemon.failed_sessions()
            failures.pop(args.backup, None)
            daemon.save_sessions(failures, daemon.failed_file())
    if args.terminal_chat and result == 0:
        return chat_with_worker(args.started_entry, args.no_status_bar)
    return result
