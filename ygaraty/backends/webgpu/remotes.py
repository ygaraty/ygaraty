"""Named SSH profiles and loopback-only remote sessions."""

import hashlib
import json
import os
import re
import secrets
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import daemon
from .status_command import fetch_status


def add_parser(commands):
    remote = commands.add_parser("remote", help="Manage SSH worker profiles")
    actions = remote.add_subparsers(dest="action", required=True)
    for action in ("add", "list", "check", "remove"):
        parser = actions.add_parser(action)
        if action != "list":
            parser.add_argument("name")
        if action == "add":
            parser.add_argument(
                "destination", help="SSH alias or user@hostname"
            )
            parser.add_argument("--port", "-p", type=int)
            parser.add_argument("--replace", action="store_true")
        if action in ("check", "list"):
            parser.add_argument("--json", action="store_true")


def profile_path():
    root = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "ygaraty" / "remotes.json"


def profiles():
    path = profile_path()
    return json.loads(path.read_text()) if path.exists() else {}


def validate(profile):
    host, port = profile["destination"], profile.get("port")
    if not re.fullmatch(r"(?:[\w][\w.-]*@)?[\w][\w.-]*", host):
        raise ValueError(
            "Use an SSH alias or user@hostname and an optional --port"
        )
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("SSH port must be between 1 and 65535")


def lookup(name):
    profile = profiles().get(name)
    if not profile:
        raise ValueError(f"Unknown remote {name!r}. Use ygaraty remote list.")
    validate(profile)
    return profile


def ssh(profile, *forward, split=False):
    validate(profile)
    options = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=8",
        "-o",
        "ServerAliveCountMax=2",
        "-o",
        "ControlMaster=no",
        "-S",
        "none",
    ]
    if profile.get("port"):
        options += ["-p", str(profile["port"])]
    # Only static program text goes through a shell. All data travels on stdin.
    peer = (
        Path(__file__)
        .with_name("split_peer.py" if split else "remote_peer.py")
        .read_text()
    )
    command = (
        'export PATH="$HOME/.local/share/ygaraty/venv/bin:/opt/homebrew/bin:$PATH"; '
        "py=$(command -v python3); yg=$(command -v ygaraty); "
        'if [ -n "$yg" ] && [ -x "$(dirname "$yg")/python" ]; then '
        'py="$(dirname "$yg")/python"; fi; exec "$py" -B -c '
        + shlex.quote(peer)
    )
    return [*options, *forward, profile["destination"], command]


def probe(profile):
    try:
        result = subprocess.run(
            ssh(profile),
            input='{"check":true}\n',
            capture_output=True,
            text=True,
            timeout=35,
        )
    except subprocess.TimeoutExpired:
        raise ValueError(
            "Remote check timed out. Check SSH connectivity."
        ) from None
    if result.returncode:
        reason = result.stderr.strip().splitlines()[-1:] or [
            "Remote runtime unavailable"
        ]
        raise ValueError(
            f"{reason[0]}. Verify SSH host trust and the remote Ygaraty installation."
        )
    try:
        return json.loads(result.stdout)
    except ValueError:
        raise ValueError(
            "Expected a JSON response. Check the remote shell startup output."
        ) from None


def describe(report):
    return (
        f"{report['version']} · Python {report['python']} · {report['backend']} · "
        f"{report['gpu_gib'] or 'unknown'} GiB GPU/shared · "
        f"{report['free_bytes'] / 2**30:.1f} GiB free disk · "
        f"{len(report['cached'])} cached models"
    )


def run(args):
    rows = profiles()
    if args.action == "list":
        if args.json:
            print(json.dumps(rows, indent=2))
        elif not rows:
            print("No remotes. Try ygaraty remote add NAME USER@HOST")
        else:
            for name, row in sorted(rows.items()):
                print(
                    f"{name:<16} {row['destination']}  {row.get('port') or 'SSH config'}"
                )
        return 0
    if args.action == "check":
        report = probe(lookup(args.name))
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(describe(report))
            for model in report["cached"]:
                print(
                    "  " + model["name"] + " · " + ", ".join(model["quants"])
                )
        return 0 if report["native"] else 1
    if args.action == "add":
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.name):
            raise ValueError("Choose a simple profile name without spaces")
        if args.name in rows and not args.replace:
            raise ValueError(
                "Remote already exists. Use --replace to change it."
            )
        rows[args.name] = dict(destination=args.destination, port=args.port)
        validate(rows[args.name])
    else:
        lookup(args.name)
        del rows[args.name]
    path = profile_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False
    ) as out:
        json.dump(rows, out, indent=2)
    Path(out.name).replace(path)
    print(
        f"{'Saved' if args.action == 'add' else 'Removed'} remote {args.name}"
    )
    return 0


def start(argv, args):
    from .preview import plan

    if isinstance(args.remote, list):
        if len(args.remote) > 1:
            from .split_run import start_split

            return start_split(argv, args)
        args.remote = args.remote[0]
    profile = lookup(args.remote)
    if (
        args.contributors != 1
        or args.lan
        or args.public
        or args.public_url
        or args.host != "127.0.0.1"
        or args.no_auth
        or args.prepare_only
        or args.bundle_url
        or args.splits
        or args.save_config
    ):
        raise ValueError(
            "Remote runs require one worker and authenticated loopback HTTP"
        )
    if not args.model or not 1 <= args.port <= 65535:
        raise ValueError("Select a model and a valid --port")
    from .checkpoints.source import parse_model_ref

    local_input = (
        args.bundle
        or args.checkpoint
        or args.workspace
        or parse_model_ref(args.model).kind in {"local_file", "local_dir"}
    )
    if args.coordinator is None:
        args.coordinator = "local" if local_input else "remote"
    if args.coordinator == "remote" and local_input:
        raise ValueError(
            "Remove local paths and use --remote-model for weights on the remote coordinator"
        )
    if args.dry_run:
        roles = dict(
            model=args.model,
            coordinator=args.coordinator,
            worker=args.remote,
            port=args.port,
            transport="SSH loopback",
        )
        print(
            json.dumps(roles)
            if args.json
            else f"{args.model} · coordinator {args.coordinator} · worker {args.remote} · SSH loopback {args.port}"
        )
        return 0
    if args.json:
        raise ValueError("Use --dry-run with --json")
    if os.environ.get("YGARATY_REMOTE_JOB"):
        return supervise(
            args, json.loads(os.environ.pop("YGARATY_REMOTE_JOB"))
        )
    print(
        f"Coordinator · {args.coordinator}   Worker · {args.remote}   Local port · {args.port}",
        flush=True,
    )
    with socket.socket() as test:
        test.bind(("127.0.0.1", args.port))
    if any(
        row["port"] == args.port for row in daemon.load_sessions().values()
    ):
        raise ValueError("Port already registered. Use another --port.")
    report = probe(profile)
    print(describe(report))
    if not report["native"]:
        raise ValueError(
            "Remote native toolchain unavailable. Run ygaraty doctor on the remote."
        )
    if args.quant == "auto":
        from .catalog import auto_quant

        if args.remote_model:
            raise ValueError(
                "Omit --quant auto for an explicit --remote-model path"
            )
        memory = report.get("gpu_gib") or report.get("ram_gib")
        args.quant = auto_quant(
            args.model,
            args.memory_gb or (memory * 0.75 if memory else None),
            context=args.context,
            slots=args.slots,
            folder=args.checkpoint,
            registry_only=args.coordinator == "remote",
        )
        print(f"Selected {args.quant}")
    if args.coordinator == "local":
        preview = plan(args)
        for note in preview["notes"]:
            if "Insufficient" in note:
                raise ValueError(
                    "Local coordinator: "
                    + note
                    + " Try --coordinator remote without local paths."
                )
    if report["free_bytes"] < 128 << 20:
        raise ValueError("Remote cache has less than 128 MiB free.")
    tag = hashlib.sha256(
        json.dumps(
            [
                args.model,
                args.context,
                args.quant,
                args.generate,
                args.remote_model,
                profile,
                args.coordinator,
                args.port,
            ]
        ).encode()
    ).hexdigest()[:20]
    root = daemon.sessions_file().parent / "remote" / tag
    workspace = (args.workspace or root).resolve()
    job = dict(
        profile=profile,
        coordinator=args.coordinator,
        quant=args.quant,
        workspace=str(workspace),
        tag=tag,
        port=20000 + secrets.randbelow(40000),
    )
    args.workspace = workspace
    return daemon.start_background(argv, args, remote_job=job)


def options(args):
    opts = [
        "--workers",
        "1",
        "--route",
        "relay",
        "--no-terminal-chat",
        "--host",
        "127.0.0.1",
        "--slots",
        str(args.slots),
        "--warmup",
        "--backend",
        args.backend,
        "--speculative",
        args.speculative,
    ]
    for name, value in (
        ("--context", args.context),
        ("--quant", args.quant),
        ("--max-tokens", args.generate),
        ("--memory-gb", args.memory_gb),
    ):
        if value is not None:
            opts.extend([name, str(value)])
    return opts


def supervise(args, job):
    """Own only this run's foreground coordinator and SSH subprocess."""
    args.quant = job["quant"]
    remote = job["coordinator"] == "remote"
    root, port = Path(job["workspace"]), job["port"]
    base = f"http://127.0.0.1:{args.port}"
    links = {"chat": base + "/chat", "api": base + "/v1"}
    state = SimpleNamespace(keys=root / "keys", model_id=args.model)
    owner = state.keys / "owner.key"
    local = None
    opened = False
    last = None

    def publish(value):
        nonlocal last
        if value != last:
            daemon.publish_state(state, links, value)
            print(f"  {args.remote} · {value}", flush=True)
            last = value

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    payload = dict(port=port)
    try:
        if remote:
            forwarding = ["-L", f"127.0.0.1:{args.port}:127.0.0.1:{port}"]
            remote_args = [
                "run",
                args.model,
                "--port",
                str(port),
                *options(args),
            ]
            if args.remote_model:
                path = Path(args.remote_model)
                if path.name == "bundle.json":
                    remote_args.extend(["--bundle", str(path)])
                elif path.suffix == ".gguf" and args.model.lower() not in (
                    "qwen4",
                    "qwen4-35b-a3b",
                ):
                    remote_args.extend(
                        ["--checkpoint", str(path.parent), "--gguf", path.name]
                    )
                else:
                    remote_args.extend(["--checkpoint", str(path)])
            payload.update(workspace=job["tag"], args=remote_args)
        else:
            forwarding = ["-R", f"127.0.0.1:{port}:127.0.0.1:{args.port}"]
            cmd = [
                sys.executable,
                "-m",
                "ygaraty",
                "launch",
                args.model,
                "--port",
                str(args.port),
                "--workspace",
                str(root),
                *options(args),
            ]
            if args.bundle:
                cmd.extend(["--bundle", str(args.bundle)])
            if args.checkpoint:
                cmd.extend(
                    ["--checkpoint", str(args.checkpoint), "--gguf", args.gguf]
                )
            env = dict(os.environ)
            env.pop("YGARATY_BACKGROUND_STATE", None)
            local = subprocess.Popen(cmd, env=env)
            invite = state.keys / "contributor.url"
            while True:
                if local.poll() is not None:
                    raise ValueError("Local coordinator exited before startup")
                if invite.exists() and owner.exists():
                    try:
                        fetch_status(base, owner.read_text().strip())
                        break
                    except (ValueError, OSError):
                        pass
                time.sleep(0.5)
            parsed = urlsplit(invite.read_text().strip())
            payload["invite"] = parsed._replace(
                netloc=f"127.0.0.1:{port}"
            ).geturl()
            payload["args"] = ["join", "--runtime", "native"]
            if parsed.path == "/qwen4":
                model = args.remote_model or args.model
                if model.lower() == "qwen4":
                    model = "qwen4-35b-a3b"
                payload["args"].extend(
                    ["--model", model, "--backend", args.backend]
                )
                if args.quant:
                    payload["args"].extend(["--quant", args.quant])
            elif args.remote_model:
                payload["gguf"] = args.remote_model
        for attempt in range(4):
            if attempt:
                publish("reconnecting")
                time.sleep(2**attempt)
            link = subprocess.Popen(
                ssh(job["profile"], *forwarding),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            try:
                link.stdin.write(json.dumps(payload).encode() + b"\n")
                link.stdin.flush()
                acknowledged = False
                while link.poll() is None:
                    if local and local.poll() is not None:
                        raise ValueError("Local coordinator stopped")
                    if (
                        not acknowledged
                        and select.select([link.stdout], [], [], 1)[0]
                    ):
                        message = link.stdout.readline().strip()
                        if not message:
                            break
                        if remote:
                            if not re.fullmatch(
                                rb"[A-Za-z0-9_=-]{16,256}", message
                            ):
                                raise ValueError("Unexpected remote handshake")
                            state.keys.mkdir(
                                mode=0o700, parents=True, exist_ok=True
                            )
                            with tempfile.NamedTemporaryFile(
                                dir=state.keys, delete=False
                            ) as f:
                                f.write(message)
                            Path(f.name).replace(owner)
                        acknowledged = True
                    link.stdin.write(b".\n")
                    link.stdin.flush()
                    if acknowledged:
                        try:
                            info = fetch_status(
                                base, owner.read_text().strip()
                            )
                        except (ValueError, OSError):
                            time.sleep(1)
                            continue
                        ready = info.get("state") == "ready"
                        if "state" not in info:
                            ready = bool(info.get("workers")) and all(
                                w.get("ready") for w in info["workers"]
                            )
                        publish("ready" if ready else "loading")
                        if ready and args.open_chat and not opened:
                            opened = True
                            webbrowser.open(
                                daemon.chat_link(
                                    dict(
                                        chat_url=links["chat"], workspace=root
                                    )
                                )
                            )
                        time.sleep(2)
            except BrokenPipeError:
                pass
            finally:
                try:
                    link.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    link.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    link.terminate()
                    link.wait()
                link.stdout.close()
            if link.returncode != 255:
                raise ValueError(
                    "Remote process exited. Check the remote runtime and model path."
                )
        raise ValueError("SSH reconnect attempts exhausted")
    finally:
        if local and local.poll() is None:
            local.send_signal(signal.SIGINT)
            try:
                local.wait(timeout=4)
            except subprocess.TimeoutExpired:
                local.kill()
                local.wait()
