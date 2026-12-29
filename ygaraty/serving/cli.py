"""Public coordinator commands; help never imports serving dependencies."""

import argparse
import errno
import hashlib
import json
import os
import secrets
import sys
import uuid
from contextlib import suppress
from pathlib import Path

from ygaraty.backend_contracts.models import ModelIdentity, SessionSpec
from ygaraty.backend_contracts.protocols import RuntimeServices

from ygaraty.backends.webgpu.configuration import WebGPUConfig, json_object
from ygaraty.backends.webgpu.factory import WebGPUFactory
from .hosting import LocalAccess, MemoryLedger, SystemClock
from .networking import add_network_arguments, resolve_network


def initialize(directory, quiet=False):
    directory.mkdir(parents=True, exist_ok=True)
    names = (directory / "owner.key", directory / "contributor.key")
    if any(path.exists() for path in names):
        raise ValueError(
            "Credential files already exist; refusing to overwrite"
        )
    for path in names:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w") as output:
            output.write(secrets.token_urlsafe(32) + "\n")
    if not quiet:
        print(f"Created owner.key and contributor.key in {directory}")


def ensure_keys(directory):
    """Create owner and contributor keys once; refuse partial key sets."""
    paths = [directory / name for name in ("owner.key", "contributor.key")]
    if not any(path.exists() for path in paths):
        initialize(directory, quiet=True)
    elif not all(
        path.is_file() and path.read_text().strip() for path in paths
    ):
        raise ValueError(
            "Incomplete credentials; refusing to replace existing keys"
        )


def prepare_serve(args):
    """serve's defaults, as launch chooses them for a prepared bundle.

    The workspace holds keys/ and state/ (default runs/MODEL/N-workers, as
    launch); --keys and --state-dir still override either. Without
    --memory-gb, the GPU memory budget is the bundle's recommendation.
    """
    from ygaraty.backends.webgpu.configuration import json_object

    for name in (
        "workspace",
        "keys",
        "state_dir",
        "workers",
        "memory_gb",
        "public_url",
        "bundle_url",
    ):
        if not hasattr(args, name):
            setattr(args, name, None)
    given = dict(vars(args))
    if not 1 <= args.port <= 65535 or not 1 <= args.slots <= 16:
        raise ValueError("Require port 1–65535 and slots 1–16")
    if args.memory_gb is not None and args.memory_gb < 1:
        raise ValueError("--memory-gb must be positive")
    if args.bundle is None:
        # A supported model by name (or --bundle-url), as launch does.
        from .launch import fetch_public_bundle, require_model_and_workers

        args.model = args.model_id
        require_model_and_workers(args, "workers")
        if args.workspace is None:
            args.workspace = default_workspace(
                args.model_id, args.workers, prepare=not args.bundle_url
            )
        args.workspace = Path(args.workspace).resolve()
        if args.bundle_url:
            args.bundle = fetch_public_bundle(args, args.workers, [])
        else:
            from .launch import _add_launch_arguments, _run
            import contextlib

            preparation = argparse.ArgumentParser()
            _add_launch_arguments(preparation)
            prepared = preparation.parse_args([
                "--model", args.model_id, "--num-workers", str(args.workers),
                "--workspace", str(args.workspace), "--prepare-only", "--json",
            ])
            prepared.context = args.context
            prepared.slots = args.slots
            prepared.memory_gb = args.memory_gb
            with contextlib.redirect_stdout(sys.stderr):
                result = json.loads(_run(prepared, quiet_json=True))
            args.bundle = Path(result["bundle"])
    elif not args.model_id:
        from .launch import require_model_and_workers

        args.model = None
        require_model_and_workers(args, "workers")
    data = json_object(args.bundle.read_bytes())
    stages = len(data.get("stages") or [])
    workers = getattr(args, "workers", None)
    if workers is not None and workers != stages:
        raise ValueError(
            f"This bundle has {stages} stage(s); --num-workers must match "
            "(prepare another bundle with --splits to change it)"
        )
    args.workers = stages
    if args.workspace is None and (
        args.keys is None or args.state_dir is None
    ):
        args.workspace = default_workspace(args.model_id, stages)
    if args.keys is None:
        args.keys = args.workspace / "keys"
        ensure_keys(args.keys)
    if args.state_dir is None:
        args.state_dir = args.workspace / "state"
    if args.memory_gb is None:
        from .memory import report_memory

        try:
            args.memory_gb = report_memory(
                data, stages, args.context, args.slots, None, verbose=False
            )
        except (ValueError, KeyError, TypeError):
            args.memory_gb = 8
    if getattr(args, "save_config", False):
        from types import SimpleNamespace

        from ygaraty.backends.webgpu.config import save_config

        if args.workspace is None:
            raise ValueError("--save-config needs a workspace")
        given["workspace"] = args.workspace
        path = save_config(SimpleNamespace(**given), "serve")
        print(f"Saved settings to {path}", flush=True)
    return args


def default_workspace(model, workers, *, prepare=False):
    """runs/MODEL/N-workers (YGARATY_WORKSPACE_ROOT replaces runs)."""
    import re

    name = re.sub(r"[^A-Za-z0-9_.-]", "_", model).strip(".") or "model"
    path = (
        Path(os.environ.get("YGARATY_WORKSPACE_ROOT", "runs"))
        / name
        / f"{workers}-workers"
    )

    # Older launches saved remote bundles and keys without a bootstrap
    # receipt. Keep that session intact and reuse a stable sibling for GGUF.
    if (
        prepare
        and not (path / "bootstrap.json").exists()
        and (path / "remote-model" / "bundle.json").is_file()
    ):
        return path.with_name(path.name + "-gguf")
    return path


def print_links(args, out=None):
    """The links serve prints at startup (launch shows its own screen)."""
    import sys

    from .launch import connection_details, display_links

    links = display_links(args, connection_details(args))
    try:
        from ygaraty.desktop import record_session
        record_session(args, links["api"])
    except OSError:
        pass  # Desktop discovery must not prevent a server from starting.
    lines = [
        f"Serving {args.model_id} ({args.workers} worker"
        + ("s" if args.workers != 1 else "")
        + f", {args.slots} chat"
        + ("s" if args.slots != 1 else "")
        + " at a time)",
        f"  Contributor link (share it): {links['contribute']}",
        f"  Session page (private): {links['session']}",
        f"  Web chat (private): {links['chat']}",
        f"  API: {links['api']} · model {args.model_id} · key in "
        f"{args.keys / 'owner.key'}",
    ]
    print("\n".join(lines), file=out or sys.stdout, flush=True)


def session_spec(args):
    from .chat_contract import chat_format
    from .model_artifacts import local_file

    if args.bundle.stat().st_size > 16 << 20:
        raise ValueError("Bundle exceeds 16 MiB")
    raw = args.bundle.read_bytes()
    data = json_object(raw)
    tokenizer = local_file(args.bundle.parent, data["tokenizer"])
    if tokenizer.stat().st_size > 64 << 20:
        raise ValueError("Tokenizer exceeds 64 MiB")

    def digest(value):
        return "sha256:" + hashlib.sha256(value).hexdigest()

    index = {name: part["sha256"] for name, part in data["files"].items()}
    model = ModelIdentity(
        args.model_id,
        digest(json.dumps(index, sort_keys=True).encode()),
        digest(tokenizer.read_bytes()),
        digest(
            json.dumps(
                chat_format(data["options"].get("chat")), sort_keys=True
            ).encode()
        ),
        "bundle-defined",
    )
    config = WebGPUConfig(
        hashlib.sha256(raw).hexdigest(),
        tuple(tuple(stage["layers"]) for stage in data["stages"]),
        data["options"]["capacity"] if args.context is None else args.context,
        args.memory_gb * 1024**3,
        conversation_slots=args.slots,
        route=resolve_network(args)[0],
    )
    return SessionSpec(
        uuid.uuid4().hex, uuid.uuid4().hex, model, config.to_contract()
    )


def serve(args):
    try:
        import uvicorn

        from .server import create_app
    except ImportError as error:
        raise ValueError(
            f"Cannot load the coordinator ({error}). "
            "Install the ygaraty[server] dependencies in the Python environment "
            "running this command. From a checkout, see DEV.md."
        ) from error
    if not getattr(args, "announce", False):
        prepare_serve(args)
    args.route, args.turn_config = resolve_network(
        args, local_network=not getattr(args, "public_url", None)
    )
    spec = session_spec(args)
    clock = SystemClock()
    access = LocalAccess(
        spec,
        (args.keys / "owner.key").read_text().strip(),
        (args.keys / "contributor.key").read_text().strip(),
        args.slots,
        clock,
        no_auth=getattr(args, "no_auth", False),
    )
    services = RuntimeServices(clock, access, MemoryLedger(spec))
    factory = WebGPUFactory(
        args.bundle, args.state_dir / spec.epoch, turn=args.turn_config
    )
    app = create_app(
        factory,
        spec,
        services,
        access,
        open_status=getattr(args, "open_status", False),
        launch_quantization=getattr(args, "planned_quant", None)
        or getattr(args, "quant", None),
    )
    if not getattr(args, "announce", False):
        print_links(args)
    elif getattr(args, "request_log", False):
        print(f"Session {spec.session_id}; chat at /chat, contributors at /")
    if getattr(args, "announce", False):
        import asyncio

        from .sharing import serve_launch

        # The launch console shows links and worker progress; HTTP request
        # and server-startup lines only with --request-log.
        request_log = getattr(args, "request_log", False)
        config = uvicorn.Config(
            app,
            host=args.host,
            port=args.port,
            workers=1,
            limit_concurrency=256,
            timeout_graceful_shutdown=10,
            access_log=request_log,
            log_level="info" if request_log else "warning",
            **(
                dict(ssl_certfile=str(tls[0]), ssl_keyfile=str(tls[1]))
                if (tls := getattr(args, "tls", None))
                else {}
            ),
        )

        class LaunchServer(uvicorn.Server):
            async def shutdown(self, sockets=None):
                # Close the session first: contributors' long polls then
                # return at once instead of holding the graceful drain
                # until its timeout.
                local_proc = getattr(app.state, "local_worker", None)
                if local_proc is not None and local_proc.poll() is None:
                    local_proc.terminate()
                    with suppress(Exception):
                        local_proc.wait(timeout=5)
                    if local_proc.poll() is None:
                        local_proc.kill()
                session = getattr(app.state, "session", None)
                if session is not None:
                    with suppress(Exception):
                        await asyncio.wait_for(session.close(), 5)
                await super().shutdown(sockets)

        args._app = app
        try:
            asyncio.run(serve_launch(LaunchServer(config), app, args))
        except KeyboardInterrupt:  # uvicorn re-raises Ctrl-C after shutdown
            print("\nStopped.", flush=True)
    else:
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            workers=1,
            limit_concurrency=256,
        )


def model_command(args):
    if args.operation == "import-kyse":
        from ygaraty.checkpoints.kyse import convert_checkpoint

        print(
            json.dumps(convert_checkpoint(args.source, args.output), indent=2)
        )
        return 0

    from dataclasses import asdict

    from ygaraty.backends.webgpu.bundles import (
        BundleBuilder,
        Checkpoint,
        inspect_checkpoint,
        validate_bundle,
    )

    if args.operation == "inspect":
        result = inspect_checkpoint(args.gguf, args.config)
        print(json.dumps(result, indent=2))
        return 0 if result["compatible"] else 1
    if args.operation == "validate":
        result = validate_bundle(args.bundle)
    else:
        splits = (
            None
            if args.splits is None
            else tuple(int(n) for n in args.splits.split(","))
        )
        checkpoint = Checkpoint(
            args.gguf, args.config, args.tokenizer, args.chat_format
        )
        result = BundleBuilder(
            checkpoint,
            splits=splits,
            context_tokens=args.context,
            max_output_tokens=args.generate,
        ).prepare(args.output)
    print(json.dumps(asdict(result), default=str, indent=2))
    return 0


def model_parser(commands):
    model = commands.add_parser(
        "model", help="Inspect, prepare and validate local model bundles"
    )
    operations = model.add_subparsers(dest="operation", required=True)
    kyse = operations.add_parser(
        "import-kyse",
        help="Import a Kyse English QW35 checkpoint for one worker",
    )
    kyse.add_argument(
        "source",
        type=Path,
        help="Directory containing model.bin and tokenizer.bin",
    )
    kyse.add_argument("--output", type=Path, required=True)
    inspect = operations.add_parser(
        "inspect", help="Read local GGUF/config metadata; no inference"
    )
    prepare = operations.add_parser(
        "prepare",
        help="Build a local bundle and numerical self-test references",
    )
    validate = operations.add_parser(
        "validate",
        help="Check local hashes and fresh plans without inference",
    )
    for parser in (inspect, prepare):
        parser.add_argument("--gguf", type=Path, required=True)
        parser.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--tokenizer", type=Path, required=True)
    prepare.add_argument("--chat-format", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument(
        "--splits", help="Layer boundaries, e.g. 0,16,32; default one stage"
    )
    prepare.add_argument("--context", type=int, default=4096)
    prepare.add_argument("--generate", type=int, default=256)
    validate.add_argument("bundle", type=Path)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="ygaraty",
        description="Run AI models locally or share work across devices.",
    )
    commands = parser.add_subparsers(
        dest="command", required=True, metavar="COMMAND"
    )
    model_parser(commands)
    from . import (
        bootstrap,
        contributors,
        daemon,
        diagnostics,
        launch,
        models_cache,
        profiles,
        remotes,
        status_command,
    )
    from ygaraty.backends.webgpu import (
        catalog,
    )

    catalog.add_parser(commands)
    bootstrap.add_parser(commands)
    launch.add_parser(commands)
    launch.add_run_parser(commands)
    launch.add_run_parser(commands, switch=True)
    contributors.add_parser(commands)
    daemon.add_parsers(commands)
    diagnostics.add_parsers(commands)
    models_cache.add_parsers(commands)
    remotes.add_parser(commands)
    from . import history, workspaces

    workspaces.add_parser(commands)
    profiles.add_parser(commands)
    history.add_parser(commands)
    init = commands.add_parser(
        "init", help="Create separate owner and contributor credentials"
    )
    init.add_argument("--directory", type=Path, required=True)
    run = commands.add_parser(
        "serve",
        usage="%(prog)s --model MODEL --num-workers N [options]",
        description="Example: ygaraty serve --model s5-nano --num-workers 1",
        help="Run only the server for a model (no console, sharing or chat)",
    )
    model = run.add_argument_group("Model and workers")
    network = run.add_argument_group("Network and sharing")
    storage = run.add_argument_group("Workspace and keys")
    add_network_arguments(network)
    source = model.add_mutually_exclusive_group()
    source.add_argument(
        "--bundle", type=Path, help="Prepared bundle.json on this machine"
    )
    source.add_argument(
        "--bundle-url", help="Public HTTPS prepared bundle (needs --model)"
    )
    model.add_argument(
        "--model",
        "--model-id",
        dest="model_id",
        help="Model: a name from 'ygaraty models list' (downloads from Hugging Face), "
        "or the API name for --bundle/--bundle-url",
    )
    storage.add_argument(
        "--workspace",
        type=Path,
        help="Keys and state (default: runs/MODEL/N-workers, as launch)",
    )
    model.add_argument(
        "--num-workers",
        "--workers",
        "--contributors",
        dest="workers",
        type=int,
        help="GPU worker count: required with a model name or --bundle-url; "
        "with --bundle, must equal its stage count",
    )
    model.add_argument(
        "--context", type=int, help="Context tokens (default: the bundle's)"
    )
    model.add_argument(
        "--memory-gb",
        type=int,
        help="GPU memory cap in GiB (default: the bundle's recommendation)",
    )
    model.add_argument(
        "--slots",
        type=int,
        default=1,
        help="Concurrent conversation slots, 1–16",
    )
    network.add_argument("--host", default="127.0.0.1", help="Bind address")
    network.add_argument("--port", type=int, default=8765)
    network.add_argument(
        "--public-url",
        help="HTTPS origin that contributors reach this server at (for the "
        "printed links; also keeps --route auto off local-only WebRTC)",
    )
    storage.add_argument(
        "--keys",
        type=Path,
        help="Credential directory (default: WORKSPACE/keys, created once)",
    )
    storage.add_argument(
        "--state-dir",
        type=Path,
        help="Session state (default: WORKSPACE/state)",
    )
    run.add_argument(
        "--json", action="store_true", help="Print the --dry-run preview as JSON"
    )
    launch.add_common_arguments(run)
    status_command.add_parser(commands)
    completion = commands.add_parser(
        "completion", help="Print shell completion setup"
    )
    completion.add_argument("shell", choices=("bash", "zsh", "fish"))
    return parser, commands


def main(argv=None):
    from ygaraty.cli import suggestion

    from ygaraty.backends.webgpu import catalog

    from . import (
        bootstrap, contributors, daemon, diagnostics, launch,
        models_cache, profiles, status_command,
    )

    parser, commands = build_parser()

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and not argv[0].startswith("-") and argv[0] not in commands.choices:
        hint = suggestion(argv[0], [*commands.choices, "update", "compile", "train", "toba"])
        parser.error(f"Unknown command {argv[0]!r}.{hint} Run 'ygaraty --help'.")
    args, extra = parser.parse_known_args(argv)
    if extra:
        selected = commands.choices[args.command]
        option = extra[0].split("=", 1)[0]
        hint = ""
        if option.startswith("--"):
            hint = suggestion(option, selected._option_string_actions)
        parser.error(
            f"unrecognized arguments: {' '.join(extra)}.{hint} "
            f"Run 'ygaraty {args.command} --help'."
        )
    switching = args.command == "switch"
    if switching:
        if len(argv) < 2 or argv[1].startswith("-") or args.model:
            parser.error("Use ygaraty switch [TARGET] MODEL [options]")
        if args.model_pos:
            if len(argv) < 3 or argv[2] != args.model_pos:
                parser.error("Put TARGET and MODEL before switch options")
            target = args.replace_target
            argv = ["run", *argv[2:]]
        else:
            target = None
            argv = ["run", *argv[1:]]
        args = parser.parse_args(argv)
    using_profile = args.command == "run" and (args.model_pos or "").startswith("@")
    if using_profile:
        try:
            argv = profiles.expand(argv, args, commands.choices["run"])
            args = parser.parse_args(argv)
        except ValueError as error:
            fail(args, error)
    defaults = {}
    if args.command in {"launch", "run", "serve"}:
        from ygaraty.backends.webgpu.config import config_defaults, find_config

        try:
            path = find_config(args)
            if path is not None:
                sub = commands.choices[args.command]
                defaults = config_defaults(path, sub)
                if using_profile and args.remote:
                    defaults.pop("remote", None)
                sub.set_defaults(**defaults)
                args = parser.parse_args(argv)
        except ValueError as error:
            fail(args, error)
    try:
        if args.command == "workspace":
            from . import workspaces

            return workspaces.run(args)
        if args.command == "history":
            from . import history

            return history.run(args, commands.choices["run"])
        if args.command == "profile":
            return profiles.run(args, commands.choices["run"])
        if args.command == "remote":
            from . import remotes

            return remotes.run(args)
        if args.command == "completion":
            from .completion import SCRIPTS

            print(SCRIPTS[args.shell])
            return 0
        if args.command == "serve":
            if args.dry_run:
                from .preview import preview

                return preview(args)
            if args.json:
                raise ValueError("--json needs --dry-run for serve")
        if args.command in {"contribute", "join"}:
            return contributors.run(args)
        if args.command in {"launch", "run"}:
            if getattr(args, "live", False) and (
                not args.dry_run or len(args.remote or []) < 2
            ):
                raise ValueError("--live requires --dry-run and at least two --remote workers")
            if args.model_pos and not any(
                a.split("=")[0] in {"--model", "--model-id"} for a in argv
            ):
                args.model = args.model_pos
            if (
                args.command == "run"
                and not args.model
                and not args.json
                and not (args.bundle or args.bundle_url or args.checkpoint)
                and sys.stdin.isatty()
                and sys.stdout.isatty()
            ):
                from .preview import pick_model

                args.model = pick_model(args)
                if not args.model:
                    return 0
                argv = [*argv, "--model", args.model]
            if args.command == "run":
                if args.download_to_internal and not args.remote:
                    raise ValueError("--download-to-internal requires --remote NAME")
                if not using_profile and args.model and not (
                    args.bundle or args.bundle_url or args.checkpoint
                    or args.remote_model or args.gguf != "model.gguf"
                ):
                    from ygaraty.checkpoints.source import parse_model_ref
                    from .preview import _identity

                    if parse_model_ref(args.model).kind == "registry":
                        _identity(args.model, args.quant)
                        args.model = args.model.lower()
            if using_profile:
                profiles.validate(args)
            if args.quant == "auto" and not getattr(args, "remote", None):
                args.quant = catalog.auto_quant(
                    args.model, args.memory_gb, offline=args.dry_run,
                    folder=args.checkpoint, context=args.context, slots=args.slots,
                )
            if args.command == "run" and not os.getenv("YGARATY_BACKGROUND_STATE"):
                from .managed import run

                explicit = "port" in defaults or any(a.split("=")[0] == "--port" for a in argv)
                return run(argv, args, explicit, switching, target if switching else None)
            if getattr(args, "remote", None):
                from . import remotes

                return remotes.start(argv, args)
            if getattr(args, "remote_model", None) or getattr(args, "coordinator", "local") == "remote":
                raise ValueError("Select an SSH worker with --remote NAME")
            if args.bg and not args.dry_run and not os.getenv("YGARATY_BACKGROUND_STATE"):
                if not args.model:
                    launch.require_model_and_workers(args, "contributors")
                return daemon.start_background(argv, args)
            return launch.run(args)
        if args.command == "ps":
            return daemon.run_ps(args)
        if args.command in ("restart", "reconnect"):
            from . import recovery

            return recovery.run(args)
        if args.command == "stop":
            return daemon.run_stop(args)
        if args.command == "logs":
            return daemon.run_logs(args)
        if args.command == "open":
            return daemon.run_open(args)
        if args.command == "diagnose":
            from .health import export_report

            return export_report(args)
        if args.command == "doctor":
            return diagnostics.run_doctor(args)
        if args.command == "bench":
            return diagnostics.run_bench(args)
        if args.command == "api":
            return daemon.run_api(args)
        if args.command == "connect":
            return diagnostics.run_connect(args)
        if args.command == "pull":
            return models_cache.run_pull(args)
        if args.command == "cache":
            return models_cache.run_cache(args)
        if args.command == "ls":
            return models_cache.run_ls(args)
        if args.command == "rm":
            return models_cache.run_rm(args)
        if args.command == "models":
            return catalog.run(args)
        if args.command == "status":
            return status_command.run(args)
        if args.command == "bootstrap":
            return bootstrap.run(args)
        if args.command == "model":
            return model_command(args)
        if args.command == "init":
            initialize(args.directory)
        else:
            serve(args)
    except SystemExit as exit_error:
        # Uvicorn exits from its bind error handler.
        cause = exit_error.__context__
        if not isinstance(cause, OSError) or cause.errno != errno.EADDRINUSE:
            raise
        fail(args, cause)
    except (ValueError, OSError, KeyError) as error:
        if switching:
            args.command = "switch"
        fail(args, error)
    return 0


def fail(args, error):
    """Exit 1 for a failed command (2 stays argparse's usage error); with
    --json the message is also printed as {"error": ...} on stdout."""
    import sys

    message = (
        str(error).strip("'\"") if isinstance(error, KeyError) else str(error)
    )
    from urllib.error import URLError

    if isinstance(error, URLError) and args.command in {"run", "pull", "launch", "bench", "serve"}:
        message += ". Check the source URL and network connection. Run 'ygaraty ls' for cached models."
    if isinstance(error, OSError) and error.errno == errno.EADDRINUSE:
        message += ". Check 'ygaraty ps' or choose another port with --port."
    if getattr(args, "json", False):
        print(json.dumps({"error": message}))
    print(f"ygaraty {args.command}: error: {message}", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    raise SystemExit(main())
