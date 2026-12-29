"""User-facing setup, links and readiness for a single public model server."""

import argparse
import asyncio
import os
import signal
import sys
import time
import webbrowser
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from ygaraty.backends.progress import stage
from .bootstrap import PROFILES, Bootstrap, ModelProfile
from .model_registry import worker_runtime


def public_origin(value, host, port):
    if value:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"https", "http"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or any(c.isspace() for c in value)
        ):
            raise ValueError(
                "--public-url must be an HTTP(S) origin without a path"
            )
        # Accessing port also validates malformed port numbers.
        parsed.port
        if parsed.scheme != "https" and parsed.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
        }:
            raise ValueError(
                "Remote contributor links require an HTTPS public URL"
            )
        return value.rstrip("/")
    local = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    if ":" in local:
        local = f"[{local}]"
    return f"http://{local}:{port}"


def display_links(args, links):
    """Keep automatic output credential-free, including redirected logs."""
    import tempfile

    display = {name: url.split("#")[0] for name, url in links.items()}
    if getattr(args, "compact_run", False):
        return display
    if getattr(args, "show_invite", False) and not os.getenv("YGARATY_BACKGROUND_STATE"):
        display["contribute"] = links["contribute"]
    else:
        path = args.keys / "contributor.url"
        with tempfile.NamedTemporaryFile(mode="w", dir=args.keys, delete=False) as out:
            out.write(links["contribute"] + "\n")
        Path(out.name).replace(path)
        display["contribute"] = f"Private invitation saved to {path}"
    return display


def connection_details(args):
    origin = public_origin(args.public_url, args.host, args.port)
    contributor = (args.keys / "contributor.key").read_text().strip()
    owner = (args.keys / "owner.key").read_text().strip()
    chat = origin + "/chat"
    if not getattr(args, "no_auth", False):
        chat += "#" + urlencode({"key": owner})
    invitation = {"key": contributor}
    if tls := getattr(args, "tls", None):
        from .lan import certificate_pin

        invitation["tls-spki"] = certificate_pin(tls[0])
    if getattr(args, "native_qwen4", False):
        q4_inv = {"family": "qwen4", "key": contributor}
        if "tls-spki" in invitation:
            q4_inv["tls-spki"] = invitation["tls-spki"]
        if hf_spec := getattr(args, "hf_spec", None):
            q4_inv["hf"] = hf_spec
        return {
            "contribute": origin + "/qwen4#" + urlencode(q4_inv),
            "chat": chat,
            "api": origin + "/v1",
        }
    return {
        "contribute": origin + "/#" + urlencode(invitation),
        "session": origin + "/#" + urlencode({"owner": owner}),
        "chat": chat,
        "api": origin + "/v1",
    }


async def announce(session, args):
    """Run after ASGI startup: the link to share, live workers, then chat."""
    from .launch_screen import (
        Style, Workers, header, ready_lines, run_details, run_links, run_ready,
    )

    await asyncio.sleep(0.5)
    from ygaraty.backends.progress import finish_progress, stage
    from .daemon import publish_state

    links = connection_details(args)
    publish_state(args, links, "loading")
    # Keep credentials available for browser handoff and explicit /links only.
    display = display_links(args, links)
    compact = getattr(args, "compact_run", False)
    proc = None
    if not compact:
        header(args, display)
    elif not wants_chat(args):
        finish_progress()
        print(run_links(args, display), flush=True)
    import subprocess
    try:
        from ygaraty.desktop import open_session, record_session, resolve_session
        record_session(args, links["api"])
        if getattr(args, "toba", False):
            url, key = resolve_session(args.workspace)
            await asyncio.to_thread(open_session, url, key, probe=False)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"  Desktop handoff unavailable: {error}", flush=True)
    if getattr(args, "local_worker", False) and not (
        getattr(args, "native_qwen4", False) or getattr(args, "native_muse", False)
    ):
        env = dict(os.environ)
        if getattr(args, "local_gguf", None):
            env["YGARATY_GGUF"] = str(args.local_gguf)
        if getattr(args, "tls", None):
            env["YGARATY_LAN_CERT"] = str(args.tls[0])
        worker_cmd = [
            sys.executable,
            "-m",
            "ygaraty",
            "contribute",
            "--runtime",
            worker_runtime(args.model_id, getattr(args, "model_family", None)),
            links["contribute"],
        ]
        app = getattr(args, "_app", None)
        proc = subprocess.Popen(
            worker_cmd, env=env,
            stdout=subprocess.DEVNULL if compact else None,
            start_new_session=compact,
        )
        if app is not None:
            app.state.local_worker = proc
    if args.open_chat:
        try:
            opened = await asyncio.to_thread(webbrowser.open, links["chat"])
        except webbrowser.Error:
            opened = False
        if not opened:
            if compact and wants_chat(args):
                print(run_links(args, display), flush=True)
            else:
                print("  Open the web chat link in your browser.", flush=True)
    engine = getattr(session, "engine", None)
    if engine is not None:  # session events go to session.log only
        engine.console = getattr(args, "request_log", False)
    style = Style(sys.stdout)
    required = len(getattr(args, "memory_reports", None) or []) or getattr(
        args, "workers", 1
    )
    # In a terminal the rows are redrawn in place until the chat prompt owns
    # the screen; logs and request logging get a plain line per change.
    live = not compact and style.tty and not getattr(args, "request_log", False)
    workers = Workers(required)
    if not live:
        workers.style.tty = False
    started = getattr(args, "startup_started", time.monotonic())
    from .history import Monitor
    from .session_view import workers_view

    monitor = Monitor(args)

    def sample():
        if not monitor.id:
            return
        try:
            if getattr(args, "native_qwen4", False) or getattr(args, "native_muse", False):
                monitor.update(session.session.chat_status())
            else:
                details = session.details()
                details["workers"] = workers_view(engine_status(session) or {})
                monitor.update(dict(state=previous, details=details))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # Statistics may no longer be available during teardown.
            return

    previous, chat, quitting = None, None, False
    try:
        while True:
            if compact and proc is not None and proc.poll() is not None:
                raise ValueError(
                    f"Local worker exited with code {proc.returncode}. "
                    "Retry with --request-log for details."
                )
            state = session.snapshot().state.value
            if state != previous:
                # A worker still loading and a lost worker both report unavailable.
                publish_state(args, links, "loading" if previous is None and state == "unavailable" else state)
                if state == "ready":
                    if not compact:
                        workers.draw(engine_status(session), force=True)
                        workers.release()
                    terminal = (
                        chat is None and not quitting and wants_chat(args)
                    )
                    elapsed = time.monotonic() - started
                    if compact:
                        finish_progress()
                        print(run_details(args, "local", run_ready(args, elapsed, terminal, style)), flush=True)
                    else:
                        summary = ready_lines(
                            args, display, elapsed, terminal or chat is not None, style
                        )
                        print("\n".join(summary), flush=True)
                    if terminal:
                        from .terminal_chat import (
                            local_base,
                            own_server_opener,
                            terminal_chat,
                        )

                        owner = (args.keys / "owner.key").read_text().strip()
                        secure = bool(getattr(args, "tls", None))
                        base = local_base(args.host, args.port, secure=secure)
                        chat = asyncio.create_task(
                            terminal_chat(
                                base,
                                owner,
                                status=lambda: engine_status(session),
                                model=getattr(args, "model_id", None),
                                context=getattr(getattr(session, "engine", None), "capacity", None)
                                or getattr(args, "planned_context", None)
                                or getattr(args, "context", None),
                                links=run_links(args, links),
                                status_bar=False
                                if compact or getattr(args, "no_status_bar", False)
                                else None,
                                **(
                                    {"opener": own_server_opener()}
                                    if secure
                                    else {}
                                ),
                            )
                        )
                        live = False  # never redraw over the prompt
                elif state == "unavailable":
                    if previous == "ready" and compact:
                        print(style.warn("  Local worker disconnected."), flush=True)
                        started = time.monotonic()
                    elif previous == "ready":
                        print(
                            "\n  "
                            + style.warn(
                                "! A worker left. Waiting for someone to "
                                "open the link again:"
                            )
                            + "\n    "
                            + display["contribute"]
                            + "\n",
                            flush=True,
                        )
                        started = time.monotonic()
                    workers = Workers(required)
                    if not live:
                        workers.style.tty = False
                else:
                    print(f"  Session {state}.", flush=True)
                if compact and state == "unavailable":
                    stage("Worker", "Waiting for worker and warmup")
                previous = state
            sample()
            if not compact and state == "unavailable":
                workers.draw(engine_status(session))
            if (
                chat is not None
                and chat.done()
                and not chat.cancelled()
                and chat.exception() is None
                and chat.result() == "quit"
            ):
                chat, quitting = None, True
                # The same graceful path as Ctrl-C.
                os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(1)
    finally:
        sample()
        if chat is not None:
            chat.cancel()


def wants_chat(args):
    """Terminal chat needs an interactive stdin and is on by default."""
    if getattr(args, "no_terminal_chat", False):
        return False
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def engine_status(session):
    status = getattr(getattr(session, "engine", None), "status", None)
    try:
        value = status() if status else None
    except Exception:  # progress is advisory; never stop the announcer
        return None
    return value if isinstance(value, dict) else None


class LoadingProgress:
    """Summarize contributors' reported weight loading every few seconds."""

    def __init__(self, interval=10.0, clock=time.monotonic):
        self.interval, self.clock = interval, clock
        self.last_at, self.last_line, self.last_loaded = None, None, {}

    def update(self, status):
        if not status:
            return None
        now = self.clock()
        if self.last_at is not None and now - self.last_at < self.interval:
            return None
        roster = status.get("roster", {})
        parts, loaded_now = [], {}
        for record in roster.get("contributors", []):
            stage = (record.get("assignment") or {}).get("stage", "?")
            progress = record.get("progress") or {}
            loaded, total = progress.get("loaded"), progress.get("total")
            if record.get("state") == "active":
                parts.append(f"{stage} ready")
            elif isinstance(loaded, (int, float)) and total:
                text = (
                    f"{stage} {loaded / 1e9:.2f}/{total / 1e9:.2f} GB "
                    f"{100 * loaded / total:.0f}%"
                )
                before = self.last_loaded.get(record.get("id"))
                if before is not None and self.last_at is not None:
                    rate = (loaded - before) / (now - self.last_at)
                    if rate > 0:
                        text += f" {rate / 1e6:.1f} MB/s"
                loaded_now[record.get("id")] = loaded
                parts.append(text)
            else:
                parts.append(f"{stage} {progress.get('phase') or 'joining'}")
        if not parts:
            return None
        required = roster.get("required")
        joined = len(roster.get("contributors", []))
        line = "Loading: " + " · ".join(parts)
        if required:
            line += f" ({joined} of {required} workers joined)"
        self.last_at, self.last_loaded = now, loaded_now
        if line == self.last_line:
            return None
        self.last_line = line
        return line


def configure_prepared_memory(
    launch, workers, context, slots, cap=None, reports_out=None
):
    from ygaraty.backends.webgpu.configuration import json_object
    from .memory import report_memory

    launch.memory_gb = report_memory(
        json_object(launch.bundle.read_bytes()),
        workers,
        context,
        slots,
        cap,
        verbose=reports_out is None,
        reports_out=reports_out,
    )


def add_common_arguments(parser):
    """Options launch and serve share beyond the network ones."""
    parser = parser.add_argument_group("Status and configuration")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview memory, storage, downloads and workers offline without starting",
    )
    parser.add_argument(
        "--show-invite", action="store_true",
        help="Print the private contributor invitation in the foreground",
    )
    parser.add_argument(
        "--open-status",
        action="store_true",
        help="Show the session page's status and statistics without a key "
        "(default: owner or contributor key required)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Read defaults from this TOML file (default: WORKSPACE/"
        "ygaraty.toml, then ./ygaraty.toml); flags override it",
    )
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="Write this command's settings to WORKSPACE/ygaraty.toml so "
        "'ygaraty launch --workspace WORKSPACE' (or 'ygaraty launch' in that "
        "directory) repeats it",
    )


def _add_launch_arguments(parser):
    parser.add_argument("--toba", action="store_true", help="Open the macOS Tobá app attached to this session")
    from .networking import add_network_arguments

    model = parser.add_argument_group("Model and weights")
    workers = parser.add_argument_group("Workers and memory")
    generation = parser.add_argument_group("Generation")
    network = parser.add_argument_group("Network and sharing")
    session = parser.add_argument_group("Chat and session")
    add_network_arguments(network)
    source = model.add_mutually_exclusive_group()
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="GGUF/config/tokenizer or raw Kyse directory",
    )
    source.add_argument(
        "--bundle", type=Path, help="Existing prepared bundle.json"
    )
    source.add_argument(
        "--bundle-url",
        help="Explicit HTTPS prepared bundle; model aliases use Hugging Face",
    )
    session.add_argument(
        "--workspace",
        type=Path,
        help="Cache and keys (default: runs/MODEL/N-workers)",
    )
    model.add_argument(
        "model_pos",
        metavar="MODEL",
        nargs="?",
        help="Model: HF repo (org/repo[:QUANT]), local folder/.gguf, or registry alias",
    )
    model.add_argument(
        "--model",
        "--model-id",
        help="Model: HF repo, local path, or name from 'ygaraty models list'",
    )
    model.add_argument(
        "--quant",
        help="Quantization selector for HF repos or multi-quant folders (e.g. IQ2_S, Q4_K_M)",
    )
    workers.add_argument(
        "--backend",
        choices=("auto", "metal", "vulkan", "webgpu"),
        default="auto",
        help="Compute backend for local/native workers (default: auto)",
    )
    workers.add_argument(
        "--mode",
        choices=("auto", "text", "vision"),
        default="auto",
        help="Input modality mode: auto (enable vision if supported), text (skip mmproj), or vision (require mmproj)",
    )
    workers.add_argument(
        "--vision-placement",
        choices=("auto", "coordinator", "stage0", "worker"),
        default="auto",
        help="Where to run multimodal mmproj vision encoding (default: auto)",
    )
    model.add_argument(
        "--gguf",
        default="model.gguf",
        help="Checkpoint filename (first shard for split GGUF)",
    )
    workers.add_argument("--splits", help="Layer boundaries, e.g. 0,8,16,24,32")
    workers.add_argument(
        "--num-workers",
        "--workers",
        "--contributors",
        dest="contributors",
        type=int,
        help="GPU worker count (default: 1 for 'run', 2 for Qwen4 'launch')",
    )
    workers.add_argument(
        "--context", type=int,
        help="Total prompt and reply tokens. Checkpoint default: 4096. "
             "Verified one-worker Metal presets support 32768."
    )
    generation.add_argument(
        "--max-tokens",
        "--generate",
        dest="generate",
        type=int,
        help="Maximum output tokens per reply",
    )
    workers.add_argument(
        "--memory-gb",
        type=int,
        help="Optional GPU memory cap in GiB; must cover the recommendation",
    )
    workers.add_argument(
        "--slots",
        type=int,
        default=1,
        help="Concurrent conversation slots, 1–16",
    )
    generation.add_argument(
        "--warmup",
        action="store_true",
        help="Run a short warmup pass after workers join so shaders and caches are hot before the first chat",
    )
    generation.add_argument(
        "--speculative",
        choices=("auto", "off", "mtp", "dflash"),
        default="auto",
        help="Speculative decoding mode (default: auto)",
    )
    generation.add_argument(
        "--draft-tokens",
        "--mtp-drafts",
        dest="mtp_drafts",
        type=int,
        choices=tuple(range(8)),
        default=1,
        help="Speculative draft tokens per step (MTP 1-2 or DFlash2 1-7; 0 disables, default 1)",
    )
    generation.add_argument(
        "--drafter",
        type=Path,
        help="Optional local drafter path (DFlash2 directory or MTP GGUF)",
    )
    workers.add_argument(
        "--local-worker",
        action="store_true",
        help="Automatically start a local native GPU worker alongside the server",
    )
    network.add_argument(
        "--host",
        default="127.0.0.1",
        help="Local bind address (public sharing works on loopback)",
    )
    network.add_argument("--port", type=int, default=8765, help="Local port (run defaults to the first free port from 8765)")
    # Local by default; --lan for this network, --public for the internet.
    sharing = network.add_mutually_exclusive_group()
    sharing.add_argument(
        "--lan",
        nargs="?",
        const="auto",
        metavar="ADDRESS",
        help="Share on the local network: HTTPS links with this machine's "
        "LAN address (or ADDRESS) and a self-signed certificate that each "
        "device accepts once",
    )
    sharing.add_argument(
        "--public",
        action="store_true",
        help="Share on the internet through a free Cloudflare quick tunnel "
        "(needs cloudflared; temporary https://*.trycloudflare.com address)",
    )
    sharing.add_argument(
        "--local",
        action="store_true",
        help="Run locally only (the default; kept for compatibility)",
    )
    sharing.add_argument(
        "--public-url",
        help="Use your own HTTPS origin instead of an automatic tunnel",
    )
    session.add_argument(
        "--open-chat",
        action="store_true",
        help="Open private chat in this machine's browser. SSH runs continue in the background",
    )
    session.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare model and keys without starting",
    )
    session.add_argument(
        "--no-terminal-chat",
        action="store_true",
        help="Do not open a chat prompt in this terminal once the model "
        "is ready",
    )
    add_common_arguments(parser)
    session.add_argument(
        "--json",
        action="store_true",
        help="Print --dry-run or --prepare-only results as JSON",
    )
    session.add_argument(
        "--no-status-bar",
        action="store_true",
        help="Do not pin a session status line to the top of the terminal "
        "chat (also YGARATY_NO_STATUS_BAR=1)",
    )
    session.add_argument(
        "--request-log",
        action="store_true",
        help="Print HTTP requests and contributor session events "
        "(default: only links and worker loading progress)",
    )
    network.add_argument(
        "--serve-weights",
        action="store_true",
        help="Download public weights here and serve them to contributors "
        "(default: contributors download directly from public storage)",
    )
    network.add_argument(
        "--no-auth",
        action="store_true",
        help="Allow unauthenticated local API/chat access on loopback (127.0.0.1/localhost only)",
    )
    session.add_argument(
        "--bg",
        "--daemon",
        dest="bg",
        action="store_true",
        help="Run in the background (detached; uses caffeinate on macOS; manage with ps/stop/logs/open)",
    )


def add_parser(commands):
    parser = commands.add_parser(
        "launch", help="Set up a server, share a link and chat",
        usage="%(prog)s [MODEL] [--num-workers N] [options]",
        description="Example: ygaraty launch s5-nano --num-workers 2 --lan",
    )
    _add_launch_arguments(parser)
    return parser


def add_run_parser(commands, *, switch=False):
    """Single-command local run: 1 worker + auto-spawned native GPU worker."""
    sub = commands.add_parser(
        "switch" if switch else "run",
        usage="%(prog)s [TARGET] MODEL [options]" if switch else "%(prog)s [MODEL] [options]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=("Replace a background session on its port and wait for readiness. "
                     "Put the optional session target before the model. "
                     "Specify --remote for SSH workers, otherwise the replacement runs locally.")
                    if switch else "Omit MODEL to choose interactively. Use --dry-run to preview resources.\n\n"
                    "Examples\n  ygaraty run s5-nano\n"
                    "  ygaraty run s5-nano --open-chat\n"
                    "  ygaraty run qwen3.5-0.8b --remote studio --terminal-chat\n"
                    "  ygaraty run @coding --wait  # saved profile\n"
                    "  ygaraty run ./model.gguf --bg\n"
                    "  ygaraty run qwen3.8-27b --remote first --remote second --open-chat",
        help="Run a model locally in one command (HF repo, local folder, or alias)",
    )
    if switch:
        sub.add_argument("replace_target", metavar="TARGET_OR_MODEL",
                         help="Replacement model or session target followed by MODEL")
    _add_launch_arguments(sub)
    if not switch:
        sub.add_argument("--terminal-chat", action="store_true",
                         help="Wait for SSH workers and chat here. /quit stops this session, Ctrl-D detaches.")
    sub.add_argument("--name", help="Unique background session name (implies --bg)")
    sub.add_argument("--wait", action="store_true",
                     help="Start in the background and wait for worker readiness and warmup")
    sub.add_argument("--timeout", type=int, default=600, metavar="SECONDS",
                     help="Readiness timeout for --wait, --terminal-chat or switch (default 600 seconds)")
    sub.add_argument("--live", action="store_true",
                     help="With --dry-run and multiple --remote workers, inspect cached weights and plan the split over SSH")
    sub.add_argument("--remote", metavar="NAME", action="append",
                     help="SSH worker profile. Repeat in layer order for a split. In a terminal, follow startup until ready unless --bg is set.")
    sub.add_argument("--coordinator", choices=("local", "remote"),
                     help="Qwen4 uses a local coordinator with weights on the SSH worker. Other single-worker runs by name default to remote coordination.")
    sub.add_argument("--download-to-internal", action="store_true",
                     help="Allow downloads to the SSH worker's internal cache if its model cache is offline")
    sub.add_argument("--remote-model", help="Model path on the remote (a GGUF file for a local coordinator)")
    sub.set_defaults(contributors=1, local_worker=True, warmup=True)
    return sub


def require_model_and_workers(args, workers_dest):
    """launch and serve: --model and --num-workers are needed (from flags or
    the config file); without --model, list the supported models."""
    if not (args.model or "").strip():
        from ygaraty.backends.webgpu.catalog import catalog

        if getattr(args, "command", None) == "run":
            raise ValueError("Choose a model with 'ygaraty models' or try 'ygaraty run s5-nano'.")
        names = ", ".join(row["model"] for row in catalog())
        raise ValueError(
            "--model is required. Supported models: "
            f"{names} (details: ygaraty models list). With --bundle, "
            "--checkpoint or --bundle-url, --model is the API model name"
        )
    if getattr(args, workers_dest) is None:
        raise ValueError(
            "--num-workers is required: how many GPU workers share the model "
            "(for example, --num-workers 1)."
        )


def run(args):
    if getattr(args, "model_pos", None) and not args.model:
        args.model = args.model_pos
    if getattr(args, "speculative", "auto") == "off":
        args.mtp_drafts = 0
    if (
        getattr(args, "model", None)
        and args.model.lower() in {"qwen4", "qwen4-35b-a3b"}
        and args.contributors is None
    ):
        args.contributors = 2
    if (
        getattr(args, "model", None)
        and args.model.lower()
        in {
            "muse-glimmer",
            "muse-glimmer-1.5-30b-nvfp4",
            "meta-models/muse-glimmer-1.5-30b-nvfp4",
            "pascal-mini",
            "pascal-mini-base",
            "aspaslabs/pascal-mini-base",
        }
        and args.contributors is None
    ):
        args.contributors = 1
    # As given (flags and config file), before preparation fills in paths
    # and defaults: what --save-config writes.
    args.given = dict(vars(args))
    require_model_and_workers(args, "contributors")
    if getattr(args, "dry_run", False):
        from .preview import preview

        return preview(args)
    if getattr(args, "json", False):
        if not args.prepare_only:
            raise ValueError("--json needs --prepare-only or --dry-run")
        # Progress lines go to stderr so stdout holds only the JSON.
        import contextlib

        with contextlib.redirect_stdout(sys.stderr):
            prepared = _run(args, quiet_json=True)
        print(prepared)
        return 0
    from .history import foreground

    with foreground(args):
        return _start(args)


def _start(args):
    if (
        getattr(args, "command", None) == "run"
        and args.contributors == 1
        and args.local_worker
        and not (args.lan or args.public or args.public_url)
        and not (args.request_log or args.prepare_only)
    ):
        from ygaraty.backends.progress import run_progress

        args.compact_run = True
        with run_progress(args.model):
            return _run(args)
    return _run(args)


def _run(args, quiet_json=False):
    from types import SimpleNamespace

    from ygaraty.backends.webgpu.bundles import inspect_checkpoint, validate_bundle
    from .cli import default_workspace, ensure_keys, serve
    from .networking import resolve_network

    args.startup_started = time.monotonic()
    stage("Model", "Reading worker metadata" if os.getenv("YGARATY_QWEN4_SSH_METADATA")
          else "Resolving weights", quiet=quiet_json)
    if type(args.contributors) is not int or not 1 <= args.contributors <= 26:
        raise ValueError("--num-workers must be between 1 and 26")

    if args.model.lower() in {"qwen4", "qwen4-35b-a3b"} and not (args.bundle or args.bundle_url):
        from ygaraty.backends.native.qwen4_launch import run
        return run(args)
    if args.model.lower() in {
        "muse-glimmer",
        "muse-glimmer-1.5-30b-nvfp4",
        "meta-models/muse-glimmer-1.5-30b-nvfp4",
    } and not (args.bundle or args.bundle_url):
        from ygaraty.backends.native.engines.muse_launch import run as run_muse
        return run_muse(args)
    if args.model.lower() in {
        "pascal-mini",
        "pascal-mini-base",
        "aspaslabs/pascal-mini-base",
    } and not (args.bundle or args.bundle_url):
        from ygaraty.backends.native.engines.pascal_launch import run as run_pascal
        return run_pascal(args)

    mode = getattr(args, "mode", "auto")
    if mode == "text":
        os.environ["YGARATY_MODE"] = "text"
    elif mode == "vision":
        os.environ["YGARATY_MODE"] = "vision"
    else:
        os.environ.pop("YGARATY_MODE", None)
    vision_placement = getattr(args, "vision_placement", "auto")
    if vision_placement and vision_placement != "auto":
        os.environ["YGARATY_VISION_PLACEMENT"] = vision_placement
    else:
        os.environ.pop("YGARATY_VISION_PLACEMENT", None)

    metadata_repo = None
    layout = None
    if not (args.bundle or args.bundle_url) and args.checkpoint is None:
        from ygaraty.checkpoints.source import find_mmproj_gguf, parse_model_ref, resolve_model_source
        ref = parse_model_ref(args.model, quant=getattr(args, "quant", None))
        layout = resolve_model_source(
            args.model, quant=getattr(args, "quant", None), quiet=quiet_json,
            workspace=args.workspace or default_workspace(args.model, args.contributors, prepare=True),
            include_mmproj=(mode != "text"),
        )
        if mode == "vision" and layout is not None:
            env_mmproj = os.environ.get("YGARATY_MMPROJ")
            has_mmproj = bool(env_mmproj and Path(env_mmproj).expanduser().is_file()) or (
                find_mmproj_gguf(layout.root) is not None
            )
            if not has_mmproj:
                raise SystemExit(
                    f"ygaraty run: error: --mode vision requires an mmproj-*.gguf sidecar for {args.model!r} "
                    f"(none found in {layout.root}; pass YGARATY_MMPROJ or choose a vision model like qwen3.5-0.8b)"
                )
        if layout is None:
            from ygaraty.backends.webgpu.catalog import unknown_model

            raise unknown_model(args.model)
        if layout.family == "qwen4":
            from ygaraty.backends.native.qwen4_launch import run as run_qwen4

            return run_qwen4(args, resolved=layout)

        from .model_registry import load

        records = load().models
        record = None
        if ref.kind == "registry":
            record = records.get(ref.target.lower())
        elif ref.kind == "hf_repo":
            record = next(
                (r for r in records.values() if r.hf and r.hf.repo == ref.target),
                None,
            )
        if record and record.hf:
            metadata_repo = record.hf.metadata_repo
        args.checkpoint = layout.gguf.parent
        args.gguf = layout.gguf.name
        args.model = record.model_id if record else layout.gguf.stem

    route, turn_config = resolve_network(
        args,
        local_network=not getattr(args, "public", False)
        and not args.public_url,
    )
    public_origin(args.public_url, args.host, args.port)
    if not 1 <= args.port <= 65535 or not 1 <= args.slots <= 16:
        raise ValueError("Require port 1–65535 and slots 1–16")
    if args.memory_gb is not None and args.memory_gb < 1:
        raise ValueError("--memory-gb must be positive")
    if args.context is not None and args.context < 1:
        raise ValueError("--context must be positive")
    contributors = args.contributors
    memory_reports = []  # the estimate per worker, for the launch screen
    if args.workspace is None:
        from .managed import generation_workspace

        prepare = not (args.bundle or args.bundle_url)
        path = default_workspace(args.model, contributors, prepare=prepare)
        args.workspace = generation_workspace(args, path) if prepare else path
        if path.name.endswith("-workers-gguf"):
            stage(
                "Workspace",
                f"Keeping the older remote session. Using {args.workspace}",
                quiet=quiet_json,
            )
    args.workspace = args.workspace.resolve()
    if args.checkpoint:
        from ygaraty.checkpoints.kyse import launch_checkpoint

        args.checkpoint = launch_checkpoint(
            args.checkpoint, args.workspace, contributors
        )
    tls = None
    if getattr(args, "lan", None):
        from .lan import check_address, lan_address, lan_certificate

        address = (
            lan_address() if args.lan == "auto" else check_address(args.lan)
        )
        if args.host in {"127.0.0.1", "localhost", "::1"}:
            args.host = "0.0.0.0"  # reachable from the network
        tls = lan_certificate(args.workspace / ".lan", address)
        host = f"[{address}]" if ":" in address else address
        args.public_url = f"https://{host}:{args.port}"
    if getattr(args, "public", False) and not args.prepare_only:
        from .sharing import PublicTunnel

        # Check local prerequisites before preparing or downloading a model.
        PublicTunnel(
            args.host, args.port, args.workspace / ".tunnel"
        ).command()
    downloaded = bool(args.bundle_url)
    if downloaded:
        args.bundle = fetch_public_bundle(args, contributors, memory_reports)
    if args.bundle:
        if args.splits is not None or args.generate is not None:
            raise ValueError(
                "--splits and --generate are preparation settings; "
                "use --checkpoint"
            )
        stage("Workspace", "Validating prepared bundle", quiet=quiet_json)
        validate_bundle(args.bundle)
        if not downloaded:
            from ygaraty.backends.webgpu.configuration import json_object
            from .memory import report_memory

            args.memory_gb = report_memory(
                json_object(args.bundle.read_bytes()),
                contributors,
                args.context,
                args.slots,
                args.memory_gb,
                verbose=False,
                reports_out=memory_reports,
            )
        launch = SimpleNamespace(
            bundle=args.bundle.resolve(),
            model_id=args.model,
            keys=args.workspace / "keys",
            state_dir=args.workspace / "state",
            context=args.context,
            memory_gb=args.memory_gb or 8,
            slots=args.slots,
            host=args.host,
            port=args.port,
        )
        ensure_keys(launch.keys)
    else:
        profile = PROFILES.get(args.model)
        local_gguf = None
        if profile is None:
            if Path(args.gguf).name != args.gguf:
                raise ValueError(
                    "--gguf must be a filename inside --checkpoint"
                )
            local_gguf = args.checkpoint / args.gguf
            cfg_path = args.checkpoint / "config.json"
            if not cfg_path.is_file() and local_gguf.is_file():
                import hashlib
                import tempfile
                from ygaraty.checkpoints.source import synthesize_gguf_metadata

                meta_key = hashlib.sha256(str(local_gguf.resolve()).encode()).hexdigest()[:16]
                cfg_path, _ = synthesize_gguf_metadata(
                    local_gguf, Path(tempfile.gettempdir()) / f"ygaraty-meta-{meta_key}"
                )
            report = inspect_checkpoint(local_gguf, cfg_path)
            if not report["compatible"]:
                raise ValueError("Checkpoint is not supported by this backend")
            layers = report["geometry"]["layers"]
            profile = ModelProfile(
                args.model,
                report["family"],
                layers,
                (0, layers),
                8,
                "Local checkpoint",
                "Requires model/device validation",
            )
        if contributors > profile.layers:
            raise ValueError("Worker count cannot exceed model layer count")
        if len(profile.splits) - 1 == contributors:
            splits = profile.splits
        elif local_gguf is not None and local_gguf.is_file() and contributors > 1:
            from ygaraty.checkpoints.gguf_remote import read_header
            from ygaraty.compiler.planners.gguf_planner import (
                GIB,
                WorkerProfile,
                extract_gguf_profile,
                plan_distributed_stages,
            )

            hdr = read_header(local_gguf)
            g_manifest = {
                "paths": [str(local_gguf)],
                "config": {
                    "family": profile.family,
                    "layers": profile.layers,
                    "context": args.context or 4096,
                    **hdr.metadata,
                },
                "tensors": {
                    name: {
                        "shard": 0,
                        "offset": int(t.offset),
                        "nbytes": int(t.nbytes),
                        "shape": list(t.shape),
                        "kind": str(t.kind),
                    }
                    for name, t in hdr.tensors.items()
                },
            }
            budget = int((args.memory_gb or profile.memory_gb or 16) * GIB)
            workers = [
                WorkerProfile(memory_budget_bytes=budget, name=f"worker-{i}")
                for i in range(contributors)
            ]
            try:
                g_prof = extract_gguf_profile(
                    g_manifest,
                    context=args.context or 4096,
                    all_experts_resident=True,
                )
                dplan = plan_distributed_stages(g_prof, workers)
                splits = tuple(dplan.bounds)
            except Exception:
                splits = tuple(
                    i * profile.layers // contributors
                    for i in range(contributors + 1)
                )
        else:
            splits = tuple(
                i * profile.layers // contributors
                for i in range(contributors + 1)
            )
        if args.splits is not None:
            splits = tuple(int(n) for n in args.splits.split(","))
            if (
                not 2 <= len(splits) <= 27
                or splits[0] != 0
                or splits[-1] != profile.layers
                or any(a >= b for a, b in zip(splits, splits[1:]))
            ):
                raise ValueError(
                    "--splits must increase from zero to the model's layer "
                    "count (at most 26 stages)"
                )
        if len(splits) - 1 != contributors:
            raise ValueError("--splits stage count must match --num-workers")
        if local_gguf is not None:  # DO-95: looped models keep their core on one worker
            from ygaraty.checkpoints.families import FAMILIES
            from ygaraty.checkpoints.gguf_remote import read_header

            family = FAMILIES.get(profile.family)
            if hasattr(family, "placement"):
                header = read_header(local_gguf)
                if args.splits is None:
                    splits = tuple(family.placement(header, contributors, capacity=args.context or 4096)["splits"])
                errors = family.check_splits(header, splits)
                if errors:
                    raise ValueError("; ".join(errors))
        profile = replace(
            profile,
            splits=splits,
            memory_gb=args.memory_gb
            or (64 if profile.family == "qwen35" else profile.memory_gb),
        )
        setup = Bootstrap(
            profile,
            args.checkpoint,
            args.workspace,
            args.gguf,
            args.context or 4096,
            args.generate if args.generate is not None else (512 if profile.family == "inkling2" else 128),
            args.host,
            args.port,
            metadata_repo=metadata_repo,
            quiet=quiet_json,
        )
        reuse = (args.workspace / "bootstrap.json").is_file()
        stage("Workspace", "Checking cached bundle" if reuse else "Preparing model and keys",
              quiet=quiet_json)
        launch = setup.prepare()
        stage("Workspace", "Reused validated bundle" if reuse else "Bundle ready",
              quiet=quiet_json)
        launch.slots = args.slots
        if profile.family == "qwen35":
            configure_prepared_memory(
                launch,
                contributors,
                args.context or 4096,
                args.slots,
                args.memory_gb,
                reports_out=memory_reports,
            )
    if getattr(args, "metal_tape_only", False):
        route, turn_config = resolve_network(args)
        launch.metal_tape_only = True
    launch.route, launch.turn_config = route, turn_config
    label = {
        "relay": "coordinator relay",
        "direct": "WebRTC with TURN fallback"
        if turn_config
        else "WebRTC on the local network, relay fallback",
        "private_turn": "WebRTC with TURN-only peer links",
    }[route.value]
    launch.route_label = label
    launch.memory_reports = memory_reports
    launch.workers = contributors
    launch.share = getattr(args, "public", False)
    no_auth = getattr(args, "no_auth", False)
    if no_auth and (
        getattr(args, "lan", None)
        or getattr(args, "public", False)
        or args.public_url
        or args.host not in ("127.0.0.1", "localhost", "::1")
    ):
        raise ValueError(
            "--no-auth is only allowed on loopback (127.0.0.1 / localhost)"
        )
    launch.history_id = getattr(args, "history_id", None)
    launch.workspace = args.workspace
    launch.planned_quant = getattr(layout, "quant", None) or getattr(args, "quant", None)
    launch.planned_tokens = args.generate if args.bundle else setup.generate
    launch.estimate = sum(row.get("recommended", 0) for row in memory_reports or [])
    launch.model_family = getattr(profile, "family", None) if "profile" in locals() else None
    launch.no_auth = no_auth
    launch.toba = getattr(args, "toba", False)
    launch.local_worker = getattr(args, "local_worker", False)
    launch.compact_run = getattr(args, "compact_run", False)
    launch.local_gguf = (
        str((args.checkpoint / args.gguf).resolve())
        if args.checkpoint and getattr(args, "gguf", None)
        and (args.checkpoint / args.gguf).is_file()
        else None
    )
    launch.public_url = args.public_url
    launch.open_chat = args.open_chat
    launch.request_log = getattr(args, "request_log", False)
    launch.tls = tls
    launch.no_terminal_chat = getattr(args, "no_terminal_chat", False)
    launch.no_status_bar = getattr(args, "no_status_bar", False)
    launch.open_status = getattr(args, "open_status", False)
    if getattr(args, "save_config", False):
        from ygaraty.backends.webgpu.config import save_config

        given = SimpleNamespace(**dict(args.given, workspace=args.workspace))
        print(f"Saved settings to {save_config(given, 'launch')}", flush=True)
    launch.show_invite = getattr(args, "show_invite", False)
    launch.announce = True
    if args.prepare_only:
        if getattr(args, "json", False):
            import json

            return json.dumps(
                    dict(
                        prepared=True,
                        model=args.model,
                        workers=contributors,
                        workspace=str(args.workspace),
                        bundle=str(launch.bundle),
                        keys=str(launch.keys),
                        context_tokens=launch.context,
                        memory_gb=launch.memory_gb,
                        memory=[
                            dict(
                                worker=row.get("worker"),
                                recommended_bytes=row.get("recommended"),
                            )
                            for row in memory_reports
                        ],
                        route=route.value,
                    ),
                    indent=2,
                )
        print(
            "Prepared. Run this command without --prepare-only to start. "
            f"Workspace: {args.workspace}"
        )
        return 0
    launch.startup_started = args.startup_started
    stage("Server", f"Starting on port {args.port} · waiting for {contributors} worker(s)")
    serve(launch)
    return 0


def fetch_public_bundle(args, contributors, memory_reports):
    """Fetch an explicitly supplied HTTPS bundle into the workspace."""
    from .downloads import fetch_workspace_bundle
    from .memory import report_memory

    if not args.bundle_url:
        raise ValueError("Use ygaraty launch --model NAME --num-workers N to download from Hugging Face")
    if getattr(args, "splits", None) is not None or getattr(args, "generate", None) is not None:
        raise ValueError("Bundle splits/generation are fixed; use --checkpoint to rebuild")

    def configure_memory(data):
        args.memory_gb = report_memory(
            data, contributors, args.context, args.slots, args.memory_gb,
            verbose=False, reports_out=memory_reports,
        )

    serve_weights = getattr(args, "serve_weights", False)
    return fetch_workspace_bundle(
        args.bundle_url, args.workspace / ("model" if serve_weights else "remote-model"),
        contributors=contributors, on_manifest=configure_memory, weights=serve_weights,
    )
