"""Named SSH profiles and loopback-only remote sessions."""

import hashlib
import json
import math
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import daemon
from .model_registry import worker_runtime
from .status_command import fetch_status


def add_parser(commands):
    remote = commands.add_parser("remote", help="Manage SSH worker profiles")
    actions = remote.add_subparsers(dest="action", required=True)
    for action in ("add", "list", "check", "update", "remove"):
        parser = actions.add_parser(action)
        if action == "list":
            parser.add_argument("--watch", "-w", action="store_true", help="Refresh live workers and sessions every 3 seconds")
            parser.add_argument(
                "--offline", action="store_true",
                help="List saved profiles without contacting workers",
            )
        else:
            parser.add_argument("name")
        if action == "add":
            parser.add_argument(
                "destination", help="SSH alias or user@hostname"
            )
            parser.add_argument("--port", "-p", type=int)
            parser.add_argument("--replace", action="store_true")
        if action == "update":
            parser.add_argument(
                "--ref",
                default="main",
                help="Public Git branch, tag or commit (default: main)",
            )
            parser.add_argument(
                "--dry-run",
                action="store_true",
                help="Check the installation without downloading or installing",
            )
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


def ssh(profile, *forward, split=False, downloads=False, cleanup=False):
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
    script = "split_peer.py" if split else "remote_peer.py"
    peer = Path(__file__).with_name("cache_peer.py" if cleanup else script).read_text()
    if downloads:
        from .remote_peer import DOWNLOAD_HOOK

        peer = "_download_fd = 1\n" + DOWNLOAD_HOOK + peer
    elif split:
        from .remote_peer import CACHE_HOOK

        peer = CACHE_HOOK + peer
    command = (
        'export PATH="$HOME/.local/share/ygaraty/venv/bin:/opt/homebrew/bin:$HOME/.deno/bin:$PATH"; '
        "py=$(command -v python3); yg=$(command -v ygaraty); "
        'if [ -n "$yg" ] && [ -x "$(dirname "$yg")/python" ]; then '
        'py="$(dirname "$yg")/python"; fi; exec "$py" -B -c '
        + shlex.quote(peer)
    )
    return [*options, *forward, profile["destination"], command]


def probe(profile, *, catalog=None):
    try:
        result = subprocess.run(
            ssh(profile),
            input=json.dumps({"check": True, **({"catalog": catalog} if catalog else {})}) + "\n",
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


def transport_lost(returncode):
    # OpenSSH uses 255 for transport loss. A killed SSH client reports a
    # negative signal number. Normal stop exits the supervisor separately.
    return returncode == 255 or returncode < 0


def check_worker(report, model):
    runtime = worker_runtime(model)
    if not report.get(runtime):
        if runtime == "deno":
            raise ValueError(
                "Inkling requires Deno on the SSH worker. Install Deno and "
                "verify it with ygaraty doctor --remote NAME."
            )
        raise ValueError(
            "Remote native toolchain unavailable. Run ygaraty doctor on the remote."
        )
    return runtime


def check_runtime(report, command, *, split=False):
    missing = report.get("missing", {}).get(command, [])
    if missing:
        raise ValueError(
            f"Remote {command} lacks {', '.join(missing)}. "
            "Update Ygaraty on the remote host."
        )
    if command not in report.get("commands", [command]) or (
        split and report.get("split") is False
    ):
        raise ValueError(
            f"Remote runtime lacks {'split inference' if split else command}. "
            "Update Ygaraty on the remote host and retry."
        )


QWEN4_NAMES = {"qwen4", "qwen4-35b-a3b"}


def lightweight(args):
    return (args.coordinator == "local" and args.model.lower() in QWEN4_NAMES
            and not args.checkpoint and not args.bundle and args.gguf == "model.gguf")


def compact_model(args, report):
    if (
        (args.coordinator == "remote" or lightweight(args))
        and args.model.lower() in QWEN4_NAMES
        and not args.remote_model
        and not args.quant
        and report.get("backend") == "metal"
        and args.backend in ("auto", "metal")
        and 0 < (report.get("ram_gib") or 0) <= 24
    ):
        if not report.get("compact_qwen4"):
            if report.get("offline_cache"):
                # Pin the small trunk even on workers with older registry defaults.
                args.quant = "IQ2_S"
                print("Selected Qwen4 IQ2_S for limited unified memory.")
                return None
            raise ValueError(
                "Qwen4 Q4_K_M can exceed this Mac's memory. "
                "Supply an IQ2_S checkpoint with --remote-model "
                "or explicitly choose --quant."
            )
        print("Selected cached Qwen4 IQ2_S for limited unified memory.")
        return report["compact_qwen4"]
    return None


def cache_label(report):
    label = report.get("offline_cache") or ""
    return label if re.fullmatch(r"[a-zA-Z0-9._ -]{1,64}", label) else "external cache"


def use_internal_cache(args, report, worker, quant):
    """Ask in the foreground, before detaching or replacing an existing session."""
    if not report.get("offline_cache"):
        return False
    from .preview import _identity

    record, repo, quant, _ = _identity(args.model, quant)
    hf = record.hf if record else None
    size = hf.download_bytes if hf and (quant or "").upper() == hf.quant else None
    if (size and (record.family == "qwen4" or hf.metadata_repo in report.get("metadata_repos", []))
            and any(row["name"].lower() == repo.lower()
                    and row.get("quant_bytes", {}).get(quant.upper()) == size
                    for row in report["cached"])):
        return True
    selection = (worker, args.model, quant)
    if getattr(args, "download_to_internal", False) or getattr(args, "approved_cache", None) == selection:
        return True
    reason = f"{cache_label(report)} is offline on {worker}."
    if sys.stdin.isatty() and sys.stderr.isatty():
        estimate = f" (~{size / 2**20:,.0f} MiB of weights plus metadata)" if size else ""
        print(f"{reason} Download all missing files for {args.model}{estimate} "
              f"from Hugging Face to {worker}'s internal cache "
              "(~/.cache/ygaraty/hf-internal)? [y/N] ", end="", file=sys.stderr, flush=True)
        if sys.stdin.readline().strip().lower() in {"y", "yes"}:
            args.approved_cache = selection
            return True
    raise ValueError(f"{reason} Reconnect the drive or use --download-to-internal.")


def describe(report):
    return (
        f"{report['version']} · Python {report['python']} · {report['backend']} · "
        f"{report['gpu_gib'] or 'unknown'} GiB GPU/shared · "
        f"{report['free_bytes'] / 2**30:.1f} GiB free disk · "
        f"{len(report['cached'])} cached models"
        + (f" · {cache_label(report)} offline · showing internal cache" if report.get("offline_cache") else "")
    )


def update_remote(args):
    profile = lookup(args.name)
    if (
        not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_./+-]*", args.ref)
        or ".." in args.ref
    ):
        raise ValueError("Use a public Git branch, tag or commit with --ref.")
    for row in daemon.load_sessions().values():
        if args.name in (row.get("remote") or "").split(","):
            raise ValueError(
                f"{args.name} is in use. Run ygaraty stop {row['id']} before updating."
            )
    verb = "Checking" if args.dry_run else "Updating"
    print(f"{verb} {args.name} · public Ygaraty ref {args.ref}", flush=True)
    job = dict(update=True, ref=args.ref, dry_run=args.dry_run)
    result = subprocess.run(
        ssh(profile), input=json.dumps(job) + "\n", text=True
    )
    if result.returncode:
        raise ValueError(
            f"Remote update failed. Run ygaraty doctor --remote {args.name} "
            "and check the updater output above."
        )
    if not args.dry_run:
        report = probe(profile)
        check_runtime(report, "run")
        check_runtime(report, "join")
        print(f"Verified {args.name} · {describe(report)}")
    return 0


def worker_inventory(profile):
    from .dashboard import telemetry

    started = time.monotonic()
    try:
        result = subprocess.run(
            ssh(profile),
            input='{"inventory":true}\n',
            capture_output=True,
            text=True,
            timeout=6,
        )
        if result.returncode:
            reason = result.stderr.lower()
            unreachable = any(
                message in reason
                for message in (
                    "timed out",
                    "host is down",
                    "no route to host",
                    "connection refused",
                    "unreachable",
                    "could not resolve",
                )
            )
            return dict(status="offline" if unreachable else "error")
        info = json.loads(result.stdout)
        processor = " ".join(info["processor"].split())
        if (
            not processor.isprintable()
            or type(info["unified_memory"]) is not bool
        ):
            return dict(status="error")
        info.setdefault("gpu_reclaim_gib", None)
        for key in ("available_ram_gib", "available_vram_gib", "gpu_reclaim_gib"):
            value = info[key]
            if value is not None and (
                type(value) not in (int, float) or not 0 <= value < math.inf
            ):
                return dict(status="error")
        return dict(
            status="online",
            latency_ms=round((time.monotonic() - started) * 1000),
            **telemetry(info),
            processor=processor,
            available_ram_gib=info["available_ram_gib"],
            available_vram_gib=info["available_vram_gib"],
            gpu_reclaim_gib=info["gpu_reclaim_gib"],
            unified_memory=info["unified_memory"],
        )
    except subprocess.TimeoutExpired:
        return dict(status="offline")
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return dict(status="error")


def list_workers(rows, args):
    from . import dashboard

    if rows and not args.offline:
        with ThreadPoolExecutor(max_workers=8) as pool:
            reports = pool.map(worker_inventory, rows.values())
            rows = {
                name: rows[name] | info for name, info in zip(rows, reports)
            }
        dashboard.enrich(rows)
    if args.json:
        print(json.dumps(rows, indent=None if getattr(args, "watch", False) else 2))
    elif not rows:
        print("No remotes. Try ygaraty remote add NAME USER@HOST")
    elif args.offline:
        for name, row in sorted(rows.items()):
            print(
                f"{name:<16} {row['destination']}  {row.get('port') or 'SSH config'}"
            )
    else:

        def memory(value):
            return "—" if value is None else f"{value:.1f} GiB"

        table = [
            ("NAME", "STATUS", "AVAIL RAM", "AVAIL VRAM", "GPU RECLAIM", "PROCESSOR", "SSH")
        ]
        for name, row in sorted(rows.items()):
            host = row["destination"]
            if row.get("port"):
                host += f":{row['port']}"
            table.append(
                (
                    name,
                    row["status"],
                    memory(row.get("available_ram_gib")),
                    "unified"
                    if row.get("unified_memory")
                    else memory(row.get("available_vram_gib")),
                    memory(row.get("gpu_reclaim_gib")),
                    row.get("processor") or "—",
                    host,
                )
            )
        widths = [max(map(len, column)) for column in zip(*table)]
        for line in table:
            print(
                "  ".join(
                    cell.ljust(n) for cell, n in zip(line, widths)
                ).rstrip()
            )
        for name, row in sorted(rows.items()):
            dashboard.details(name, row)
        if any(row["status"] == "error" for row in rows.values()):
            print("Run ygaraty remote check NAME for SSH or probe errors.")
    return 0


def run(args):
    if args.action == "update":
        return update_remote(args)
    rows = profiles()
    if args.action == "list":
        if getattr(args, "watch", False):
            from .dashboard import watch
            return watch(args, lambda: list_workers(profiles(), args))
        return list_workers(rows, args)
    if args.action == "check":
        report = probe(lookup(args.name))
        check_runtime(report, "run")
        check_runtime(report, "join")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(describe(report))
            for model in report["cached"]:
                print(
                    "  " + model["name"] + " · " + ", ".join(model["quants"])
                )
            print(f"  Native · {'ready' if report['native'] else 'unavailable'}")
            print(f"  Deno · {report.get('deno') or 'not installed'}")
        if not report["native"] and not report.get("deno") and not args.json:
            print(
                f"Check the GPU toolchain with ygaraty doctor --remote {args.name}"
            )
        return 0 if report["native"] or report.get("deno") else 1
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


def remote_resources(args, report, tag, compact):
    """Use complete worker weights or the selected registry default."""
    from . import model_registry
    from ygaraty.backends.webgpu import catalog
    from .storage import fresh_bundle_bytes

    name = args.model.lower()
    record = model_registry.load().models.get("qwen4-35b-a3b" if name == "qwen4" else name)
    if not record or not record.hf or args.remote_model:
        return
    hf = record.hf
    quant = "IQ2_S" if compact else args.quant or hf.quant
    if not quant:
        return
    quant = quant.upper()
    default = quant == (hf.quant or "").upper()
    matches = [
        item for item in report.get("cached", [])
        if item["name"].lower() in (record.model_id.lower(), hf.repo.lower())
    ]
    measured = next((size for item in matches
                     for q, size in item.get("quant_bytes", {}).items()
                     if q.upper() == quant and size), None)
    size = measured or (hf.download_bytes if default else None)
    if not size:
        return
    cached = compact or measured or any(
        "quant_bytes" not in item and quant in [q.upper() for q in item["quants"]]
        for item in matches
    )
    download = 0 if cached else size
    prepare = 0
    if record.family != "qwen4":
        if args.coordinator == "local":
            # Other native workers receive stage data from the local coordinator.
            return
        if tag not in report.get("prepared", []):
            prepare = fresh_bundle_bytes(size)
    free = report["free_bytes"]
    cache_free = report.get("cache_free_bytes", free)
    shortage = (download + prepare > free if report.get("shared_disk", True)
                else download > cache_free or prepare > free)
    print(f"  Worker disk · {download / 2**30:.2f} GiB download · "
          f"{prepare / 2**30:.2f} GiB preparation (estimated)")
    if shortage and getattr(args, "preflight", False):
        raise ValueError("Insufficient remote storage for the replacement. Check ygaraty remote check NAME.")
    if shortage:
        # A partial download or a previously prepared model can reduce actual demand.
        print("  Warning · Estimated worker disk exceeds free space. "
              "Check the remote cache and available space.")
    if record.family != "qwen4":
        estimate = catalog.estimate(record, None, args.context, args.slots)
        required = estimate["estimated_ram_bytes"]
        if measured and measured != hf.download_bytes:
            required = measured + max(512 << 20, measured // 10) + (estimate["state_bytes"] or 0)
        args.estimate = required
        memory_hint(required, report.get("available_gib"))
    else:
        # The n-gram table is disk-backed. Use the registry's resident estimate.
        args.estimate = record.memory_gb * 2**30 if quant == "IQ2_S" else None
    from .managed import check_capacity

    available = report.get("available_gib")
    if report.get("shared_gib") and report.get("shared_free_gib") is not None:
        available = max(available or 0, report["shared_free_gib"])
    check_capacity(args, getattr(args, "remote", None), args.estimate, available)
    args.planned_quant = quant


def memory_hint(required, available):
    if not required:
        return
    text = f"  Worker memory · {required / 2**30:.2f} GiB estimated"
    if available is not None:
        text += f" · {available:.2f} GiB available"
        if required > available * 2**30:
            text += " · may not fit"
    print(text, flush=True)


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
    from ygaraty.checkpoints.source import parse_model_ref

    local_input = (
        args.bundle
        or args.checkpoint
        or args.workspace
        or (args.model.lower() in QWEN4_NAMES and args.gguf != "model.gguf")
        or parse_model_ref(args.model).kind in {"local_file", "local_dir"}
    )
    if args.coordinator is None:
        args.coordinator = "local" if local_input or args.model.lower() in QWEN4_NAMES else "remote"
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
        if lightweight(args):
            roles["weights"] = "worker"
        print(
            json.dumps(roles)
            if args.json
            else f"{args.model} · coordinator {args.coordinator} · worker {args.remote} · SSH loopback {args.port}"
            + (" · weights on worker" if lightweight(args) else "")
        )
        return 0
    if args.json:
        raise ValueError("Use --dry-run with --json")
    if os.environ.get("YGARATY_REMOTE_JOB"):
        return supervise(
            args, json.loads(os.environ.pop("YGARATY_REMOTE_JOB"))
        )
    if lightweight(args):
        from importlib.util import find_spec

        if find_spec("tiktoken") is None:
            raise ValueError(
                "Local Qwen4 chat needs tiktoken. Install the qwen4 extra "
                "or use --coordinator remote."
            )
    print(
        f"Coordinator · {args.coordinator}   Worker · {args.remote}   Local port · {args.port}",
        flush=True,
    )
    if not getattr(args, "preflight", False):
        with socket.socket() as test:
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            test.bind(("127.0.0.1", args.port))
        if any(
            row["port"] == args.port for row in daemon.load_sessions().values()
        ):
            raise ValueError("Port already registered. Use another --port.")
    report = probe(profile)
    print(describe(report))
    sync_chat = False
    if args.coordinator == "remote":
        from ygaraty.backends.webgpu import browser_assets

        from .remote_peer import fingerprints

        local = fingerprints(Path(browser_assets.__file__).resolve().parent)
        sync_chat = "chat_hash" in report and local["chat_hash"] != report["chat_hash"]
        if sync_chat:
            print("  Chat · using local web assets for this session")
        if "runtime_hash" in report and local["runtime_hash"] != report["runtime_hash"]:
            print(f"  Runtime differs · check ygaraty remote update {args.remote} --dry-run")
        flags = report.get("mode_flags", [])
        if getattr(args, "mode", "auto") == "vision":
            from .model_registry import load

            name = args.model.lower()
            record = load().models.get("qwen4-35b-a3b" if name == "qwen4" else name)
            if record and "image" not in record.modalities:
                raise ValueError(f"{name} does not support vision. Choose a model with image inputs.")
            if not report.get("vision") or "--mode" not in flags:
                raise ValueError(f"Vision unavailable. Update the worker with ygaraty remote update {args.remote}.")
        if getattr(args, "vision_placement", "auto") != "auto" and "--vision-placement" not in flags:
            raise ValueError("Worker lacks --vision-placement. Update the remote runtime.")
    elif lightweight(args) and getattr(args, "mode", "auto") == "vision":
        raise ValueError("Qwen4 vision needs --coordinator remote and cached projector weights.")
    runtime = check_worker(report, args.model)
    check_runtime(report, "run" if args.coordinator == "remote" else "join")
    compact = compact_model(args, report)
    if args.quant == "auto":
        from ygaraty.backends.webgpu.catalog import auto_quant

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
            registry_only=args.coordinator == "remote" or lightweight(args),
            worker_cache=report.get("cached", []),
        )
        print(f"Selected {args.quant}")
    if args.coordinator == "local" and not lightweight(args):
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
    internal = bool(
        (args.coordinator == "remote" or lightweight(args))
        and not (args.remote_model or compact)
        and use_internal_cache(args, report, args.remote, args.quant)
    )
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
                *(["hf-internal"] if internal else []),
            ]
        ).encode()
    ).hexdigest()[:20]
    remote_resources(args, report, tag, compact)
    args.planned_backends = [report.get('backend') if runtime == 'native' else runtime]
    if getattr(args, "preflight", False):
        return 0
    root = daemon.sessions_file().parent / "remote" / tag
    workspace = (args.workspace or root).resolve()
    job = dict(
        profile=profile,
        sync_chat=sync_chat,
        mode_flags=report.get("mode_flags", []),
        internal_cache=internal,
        compact=compact,
        runtime=runtime,
        available_gib=report.get("available_gib"),
        coordinator=args.coordinator,
        quant=args.quant,
        workspace=str(workspace),
        tag=tag,
        port=20000 + secrets.randbelow(40000),
    )
    args.workspace = workspace
    return daemon.start_background(argv, args, remote_job=job)


def modality_options(args, supported):
    result = []
    for flag in ("--mode", "--vision-placement"):
        value = getattr(args, flag[2:].replace("-", "_"), "auto")
        if flag in supported and value != "auto":
            result.extend([flag, value])
    return result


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


def download_label(frame):
    phases = {
        b"@metadata": "checking Hugging Face model files",
        b"@connecting": "connecting to download server",
        b"@retry": "connection failed · trying another address",
    }
    frame = bytes(frame)
    if frame in phases:
        return phases[frame]
    match = re.fullmatch(rb"@download (\d{1,20}) (\d{1,20}) (\d{1,16}\.\d{2})", frame)
    if not match:
        raise ValueError("Invalid worker download progress")
    done, total = int(match[1]), int(match[2])
    rate = float(match[3])
    if total and done > total:
        raise ValueError("Worker download exceeded the expected size")
    unit, scale = ("GB", 1e9) if max(done, total) >= 1e9 else ("MB", 1e6)
    size = f"{done / scale:.2f}"
    if total:
        size = f"{done * 100 // total}% · {size}/{total / scale:.2f}"
    return f"download {size} {unit} · {rate:.1f} MB/s"


def consume_downloads(data, progress):
    """Remove complete leading frames, retaining partial records and JSON."""
    while data.startswith(b"@"):
        end = data.find(b"\n")
        if end > 96 or end < 0 and len(data) > 96:
            raise ValueError("Oversized worker download progress")
        if end < 0:
            return
        label = download_label(data[:end])
        del data[:end + 1]
        if progress:
            progress(label)


def fetch_qwen4_metadata(profile, checkpoint, ngram, quant, progress=None, *, internal_cache=False):
    """One bounded SSH exchange before opening the worker lease."""
    request = dict(qwen4_metadata=True, checkpoint=checkpoint, ngram=ngram, quant=quant)
    if internal_cache:
        request["internal_cache"] = True
    limit = 32 << 20
    deadline = time.monotonic() + 3600  # A first launch can download weights remotely.
    data = bytearray()
    with subprocess.Popen(ssh(profile, downloads=True), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(json.dumps(request).encode() + b"\n")
            proc.stdin.close()
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([proc.stdout], [], [], left)[0]:
                    raise ValueError("Timed out waiting for Qwen4 metadata")
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                data.extend(chunk)
                consume_downloads(data, progress)
                if len(data) > limit:
                    raise ValueError("Qwen4 metadata exceeds 32 MiB")
            if proc.wait(timeout=10):
                raise ValueError("Could not read Qwen4 metadata. Check worker version and --remote-model.")
        finally:
            if proc.poll() is None:
                proc.kill()
    try:
        metadata = json.loads(data)
        for key in ("checkpoint", "ngram"):
            path = metadata[key]
            if path is None and key == "ngram":
                continue
            if not isinstance(path, str) or not path.startswith("/") or "\0" in path:
                raise ValueError
        return metadata
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Invalid Qwen4 metadata response from SSH worker") from error


def start_coordinator(cmd, env, snapshot):
    if snapshot is None:
        return subprocess.Popen(cmd, env=env)
    # Pass the snapshot privately, without putting the vocabulary in argv or a cache.
    with tempfile.TemporaryFile() as stream:
        stream.write(snapshot)
        stream.seek(0)
        return subprocess.Popen(cmd, env=env, stdin=stream)


def wait_for_invite(local, keys, base):
    invite, owner = keys / "contributor.url", keys / "owner.key"
    while local.poll() is None:
        if invite.exists() and owner.exists():
            try:
                fetch_status(base, owner.read_text().strip())
                return urlsplit(invite.read_text().strip())
            except (ValueError, OSError):
                pass
        time.sleep(0.5)
    raise ValueError("Local coordinator exited before startup")


def stop_coordinator(local):
    if local and local.poll() is None:
        local.send_signal(signal.SIGINT)
        try:
            local.wait(timeout=4)
        except subprocess.TimeoutExpired:
            local.kill()
            local.wait()


def supervise(args, job):
    """Own only this run's foreground coordinator and SSH subprocess."""
    from .history import Monitor

    args.quant = job["quant"]
    monitor = Monitor(args)
    remote = job["coordinator"] == "remote"
    root, port = Path(job["workspace"]), job["port"]
    base = f"http://127.0.0.1:{args.port}"
    links = {"chat": base + "/chat", "api": base + "/v1"}
    state = SimpleNamespace(keys=root / "keys", model_id=args.model)
    owner = state.keys / "owner.key"
    local = None
    snapshot = None
    opened = False
    last = None

    def publish(value, detail=None):
        nonlocal last
        if (value, detail) != last:
            state.stages = [dict(name=args.remote, state=detail)] if detail else []
            daemon.publish_state(state, {} if detail else links, value)
            print(f"  {args.remote} · {detail or value}", flush=True)
            last = value, detail

    def downloading(label):
        publish("preparing", label)

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    payload = dict(port=port)
    if job.get("internal_cache"):
        payload["internal_cache"] = True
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
            if job.get("sync_chat"):
                from ygaraty.backends.webgpu import browser_assets

                from .remote_peer import chat_payload

                payload["chat_files"] = chat_payload(
                    Path(browser_assets.__file__).resolve().parent
                )
            remote_args.extend(modality_options(args, job.get("mode_flags", [])))
            if job.get("compact"):
                checkpoint, payload["ngram"] = job["compact"]
                remote_args.extend(["--checkpoint", checkpoint])
            elif args.remote_model:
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
            cmd.extend(modality_options(args, ("--mode", "--vision-placement")))
            if args.bundle:
                cmd.extend(["--bundle", str(args.bundle)])
            if args.checkpoint:
                cmd.extend(
                    ["--checkpoint", str(args.checkpoint), "--gguf", args.gguf]
                )
            elif args.model.lower() in QWEN4_NAMES and args.gguf != "model.gguf":
                cmd.extend(["--gguf", args.gguf])
            env = dict(os.environ)
            if "YGARATY_BACKGROUND_STATE" in env:
                env["YGARATY_DISCOVERY_STATE"] = env.pop("YGARATY_BACKGROUND_STATE")
            worker_model = args.remote_model or args.model
            if lightweight(args):
                publish("loading")
                print("Reading Qwen4 tokenizer and verifying weights on the worker…", flush=True)
                checkpoint, ngram = job.get("compact") or (args.remote_model, None)
                metadata = fetch_qwen4_metadata(
                    job["profile"], checkpoint, ngram, args.quant, downloading,
                    internal_cache=job.get("internal_cache", False),
                )
                publish("loading")
                from ygaraty.compiler.gguf_planner import extract_gguf_profile

                # PLE rows are read from disk on demand, not resident on the GPU.
                profile = extract_gguf_profile(metadata["manifest"], context=args.context or 32768)
                resident = profile.embed_bytes + profile.head_bytes + profile.drafter_bytes + sum(
                    layer.trunk_bytes + layer.moe_bytes + layer.kv_per_slot_bytes * args.slots
                    for layer in profile.layers
                )
                memory_hint(resident, job.get("available_gib"))
                worker_model = metadata.pop("checkpoint")
                payload["ngram"] = metadata.pop("ngram")
                env["YGARATY_QWEN4_SSH_METADATA"] = "1"
                snapshot = json.dumps(metadata, ensure_ascii=False).encode()
                del metadata
            local = start_coordinator(cmd, env, snapshot)
            parsed = wait_for_invite(local, state.keys, base)
            payload["invite"] = parsed._replace(
                netloc=f"127.0.0.1:{port}"
            ).geturl()
            payload["args"] = ["join", "--runtime", job["runtime"]]
            if parsed.path == "/qwen4":
                model = worker_model
                if model.lower() == "qwen4":
                    model = "qwen4-35b-a3b"
                payload["args"].extend(
                    ["--model", model, "--backend", args.backend]
                )
                if args.quant:
                    payload["args"].extend(["--quant", args.quant])
            elif args.remote_model:
                payload["gguf"] = args.remote_model
        from .recovery import requested

        attempt = 0
        while attempt <= 3:
            if attempt:
                publish("reconnecting")
                time.sleep(2**attempt)
                # A disconnected peer may still be releasing its private port.
                port = 20000 + secrets.randbelow(40000)
                payload["port"] = port
                if remote:
                    forwarding = [
                        "-L",
                        f"127.0.0.1:{args.port}:127.0.0.1:{port}",
                    ]
                    remote_args[remote_args.index("--port") + 1] = str(port)
                else:
                    if snapshot is not None:
                        # A Qwen4 slot belongs to a single worker for its lifetime.
                        # Drop stale queues and KV state, retaining keys and identity.
                        stop_coordinator(local)
                        local = start_coordinator(cmd, env, snapshot)
                        parsed = wait_for_invite(local, state.keys, base)
                    forwarding = [
                        "-R",
                        f"127.0.0.1:{port}:127.0.0.1:{args.port}",
                    ]
                    payload["invite"] = parsed._replace(
                        netloc=f"127.0.0.1:{port}"
                    ).geturl()
            link = subprocess.Popen(
                ssh(job["profile"], *forwarding),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                bufsize=0,  # select must see the key even after a progress record
            )
            reconnect = False
            try:
                link.stdin.write(json.dumps(payload).encode() + b"\n")
                link.stdin.flush()
                acknowledged = False
                failures = 0
                healthy_since = None
                while link.poll() is None:
                    if requested():
                        reconnect = True
                        attempt = 0
                        break
                    if local and local.poll() is not None:
                        raise ValueError("Local coordinator stopped")
                    if (
                        not acknowledged
                        and select.select([link.stdout], [], [], 1)[0]
                    ):
                        message = link.stdout.readline(258).strip()
                        if not message:
                            break
                        if remote and message.startswith(b"@"):
                            downloading(download_label(message))
                            link.stdin.write(b".\n")
                            link.stdin.flush()
                            continue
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
                            if "state" not in info or (
                                getattr(args, "mode", "auto") == "vision" and healthy_since is None
                            ):
                                info = fetch_status(
                                    base,
                                    owner.read_text().strip(),
                                    session=True,
                                )
                        except (ValueError, OSError):
                            publish("reconnecting")
                            failures += 1
                            if failures >= 5:
                                reconnect = True
                                break
                            time.sleep(1)
                            continue
                        failures = 0
                        monitor.update(info)
                        ready = (
                            info.get("state") == "ready"
                            and info.get("details", {}).get("warmed")
                            is not False
                        )
                        if ready:
                            if (healthy_since is None and getattr(args, "mode", "auto") == "vision"
                                    and "image" not in info.get("details", {}).get("modalities", [])):
                                raise ValueError("Vision was requested but the session is text-only. Check the projector and runtime.")
                            healthy_since = healthy_since or time.monotonic()
                            if time.monotonic() - healthy_since > 60:
                                attempt = 0
                        else:
                            healthy_since = None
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
            if not reconnect and not transport_lost(link.returncode):
                raise ValueError(
                    "Remote process exited. Check the remote runtime and model path."
                )
            attempt += 1
        raise ValueError(
            f"SSH retries exhausted. Run ygaraty remote check {args.remote} "
            f"and retry ygaraty reconnect {args.port}."
        )
    finally:
        stop_coordinator(local)
