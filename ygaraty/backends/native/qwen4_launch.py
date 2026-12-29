"""Native Qwen4 sessions with the standard launch links and chat clients."""

import asyncio
import json
import os
import socket
import ssl
import subprocess
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

from ygaraty.backend_contracts.models import SessionState

from ..progress import stage
from ygaraty.serving.lan import check_address, lan_address, lan_certificate
from ygaraty.serving.launch import public_origin
from ygaraty.serving.sharing import serve_launch
from .qwen4_session import (
    DEFAULT_REPLY_TOKENS,
    MAX_REPLY_TOKENS,
    handler,
    load_session,
)

REVISION = "06c1bf24df22f0045948928730f4ac8169a81f30"
SHARD = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"


class NativeServer:
    """Expose the native HTTP listener through the launch lifecycle."""

    def __init__(self, http, local_worker=None, session=None):
        self.session = session
        self.local_worker = local_worker
        self.http = http
        self.started = self.should_exit = False

    async def serve(self):
        self.http.timeout = 0.2
        self.started = True
        while not self.should_exit:
            if self.session and self.session.warmup_failed:
                raise ValueError("Qwen4 warmup failed. Check worker diagnostics before restarting.")
            if self.local_worker is not None and self.local_worker.poll() is not None:
                raise ValueError(f"Local Qwen4 worker exited with code {self.local_worker.returncode}. See worker output above.")
            await asyncio.to_thread(self.http.handle_request)


class LaunchStatus:
    def __init__(self, session):
        self.session = session
        self.engine = self

    def snapshot(self):
        return SimpleNamespace(
            state=SessionState(self.session.chat_status()["state"])
        )

    def status(self):
        from ygaraty.serving.launch_screen import STAGES

        workers = self.session.status()["workers"]
        return {
            "network": "relay",
            "roster": {
                "required": len(workers),
                "contributors": [
                    {
                        "assignment": {"stage": STAGES[w["slot"]]},
                        "state": "active",
                    }
                    for w in workers
                    if w["ready"]
                ],
            },
        }


def _resolve_qwen4_gguf(args, resolved=None):
    """Resolve Qwen4 first GGUF shard from resolved layout, --checkpoint, --gguf, or HF/cache."""
    from ..webgpu.checkpoints.source import discover_local_gguf, resolve_model_source

    if resolved is not None:
        return resolved.gguf, resolved
    quant = getattr(args, "quant", None)
    gguf = getattr(args, "checkpoint", None)
    if gguf is not None:
        if gguf.is_dir():
            cand = gguf / args.gguf if args.gguf != "model.gguf" else None
            if cand is not None and cand.is_file():
                layout = discover_local_gguf(cand, quant=quant)
                return layout.gguf, layout
            layout = discover_local_gguf(gguf, quant=quant)
            return layout.gguf, layout
        layout = discover_local_gguf(gguf, quant=quant)
        return layout.gguf, layout
    if args.gguf != "model.gguf":
        p = Path(args.gguf).expanduser()
        if p.exists():
            layout = discover_local_gguf(p, quant=quant)
            return layout.gguf, layout
        return p, None
    # Check legacy local cache first before hitting HF
    legacy = (
        Path.home()
        / ".cache/ygaraty/models/qwen4-35b-a3b"
        / REVISION
        / SHARD
    )
    if legacy.is_file() and (not quant or quant.upper() == "Q4_K_M"):
        return legacy, discover_local_gguf(legacy, quant=quant)
    # Fall back to HF / local HF cache via models.toml
    model_ref = getattr(args, "model", None) or "qwen4-35b-a3b"
    layout = resolve_model_source(model_ref, quant=quant, quiet=getattr(args, "json", False))
    if layout is not None:
        return layout.gguf, layout
    raise ValueError(
        f"Missing Qwen4 checkpoint {legacy}. "
        "Pass a local folder/.gguf, HF repo (e.g. unsloth/Qwen4-35B-A3B-GGUF:IQ2_S), "
        "or --checkpoint FIRST_SHARD.gguf"
    )


def run(args, resolved=None):
    from ygaraty.serving.cli import ensure_keys
    from ..webgpu.config import save_config

    # Check user-selected sharing before synthesizing the loopback chat URL.
    no_auth = getattr(args, "no_auth", False)
    if no_auth and (args.lan or args.public or args.public_url or args.host not in ("127.0.0.1", "localhost", "::1")):
        raise ValueError("--no-auth is only allowed on loopback (127.0.0.1 / localhost)")
    args.workers = args.contributors
    if args.workers not in (1, 2) or args.slots not in (1, 2, 4):
        raise ValueError(
            "Qwen4 supports 1 or 2 workers and 1, 2 or 4 chat slots"
        )
    output_limit = (
        DEFAULT_REPLY_TOKENS if args.generate is None else args.generate
    )
    context = 32768 if args.context is None else args.context
    max_out = max(MAX_REPLY_TOKENS, context)
    if not 2048 <= context <= 131072 or not 1 <= output_limit <= max_out:
        raise ValueError(
            f"Qwen4 supports 2048–131072 context tokens and generates 1–{max_out} tokens"
        )
    if (
        args.route not in ("auto", "relay")
        or args.turn_host
        or args.turn_secret_file
    ):
        raise ValueError("Native Qwen4 workers use coordinator relay")
    if args.memory_gb is not None or args.serve_weights or args.open_status:
        raise ValueError(
            "Qwen4 requires local GGUF shards and private session status"
        )
    if not 1 <= args.port <= 65535:
        raise ValueError("Require port 1–65535")
    bounds = [0, 40] if args.workers == 1 else [0, 16, 40]
    auto_splits = False
    if args.splits is not None:
        if str(args.splits).strip().lower() == "auto":
            auto_splits = True
        else:
            bounds = [int(x) for x in args.splits.split(",")]
    if not auto_splits and (
        len(bounds) != args.workers + 1
        or bounds[0] != 0
        or bounds[-1] != 40
        or any(a >= b for a, b in zip(bounds, bounds[1:]))
    ):
        raise ValueError(
            "Qwen4 --splits must span 0 to 40 with one interval per worker (or 'auto')"
        )
    metadata = None
    if os.environ.pop("YGARATY_QWEN4_SSH_METADATA", None) == "1":
        if args.workers != 1 or args.prepare_only or getattr(args, "local_worker", False):
            raise ValueError("Expected one remote Qwen4 worker")
        metadata = json.load(sys.stdin.buffer)
        if not isinstance(metadata, dict):
            raise ValueError("Missing Qwen4 SSH metadata")
        gguf = layout = None
    else:
        gguf, layout = _resolve_qwen4_gguf(args, resolved=resolved)
    if metadata is None and not gguf.is_file():
        raise ValueError(
            f"Missing Qwen4 checkpoint {gguf}. "
            "Pass --checkpoint FIRST_SHARD.gguf or a local HF folder"
        )
    if layout and layout.ngram_gguf and not os.environ.get("YGARATY_QWEN4_NGRAM_GGUF"):
        os.environ["YGARATY_QWEN4_NGRAM_GGUF"] = str(layout.ngram_gguf)
    args.workspace = (
        args.workspace
        or Path(os.environ.get("YGARATY_WORKSPACE_ROOT", "runs"))
        / "qwen4"
        / f"{args.workers}-workers"
    ).resolve()
    args.keys = args.workspace / "keys"
    args.native_qwen4 = True
    raw_model = getattr(args, "model", None) or getattr(args, "model_pos", None) or ""
    if "/" in raw_model and not Path(raw_model).expanduser().exists():
        args.hf_spec = raw_model
    args.context = context
    args.planned_tokens = output_limit
    args.planned_quant = getattr(layout, "quant", None) or getattr(args, "quant", None)
    args.model_id = "qwen4"
    args.share = args.public
    args.tls = None
    args.route_label = "native coordinator relay"
    if args.public_url and (args.public or args.lan):
        raise ValueError(
            "Choose one sharing mode: --lan, --public or --public-url"
        )
    if args.public_url:
        if not public_origin(args.public_url, args.host, args.port).startswith(
            "https://"
        ):
            raise ValueError(
                "Qwen4 contributor invitations require an HTTPS origin"
            )
    elif not args.public:
        if args.lan:
            address = (
                lan_address() if args.lan == "auto" else check_address(args.lan)
            )
            args.host = address
            host = f"[{address}]" if ":" in address else address
            args.public_url = f"https://{host}:{args.port}"
            args.tls = lan_certificate(args.workspace / ".lan", address)
        else:
            if args.host not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("Use --lan ADDRESS to serve Qwen4 on the network")
            address = args.host
            host = f"[{address}]" if ":" in address else address
            args.public_url = f"http://{host}:{args.port}"
            args.tls = None
    if args.share and args.host not in ("127.0.0.1", "localhost"):
        raise ValueError("Use a loopback --host for the public Qwen4 tunnel")
    ensure_keys(args.keys)
    mtp_drafts = getattr(args, "mtp_drafts", 1)
    if getattr(args, "speculative", "auto") == "off":
        mtp_drafts = 0
    stage("Workspace", "Loading Qwen4 session", quiet=args.json)
    session = load_session(
        gguf,
        args.workers,
        bounds if len(bounds) > 2 else bounds[1],
        (args.keys / "contributor.key").read_text().strip(),
        (args.keys / "owner.key").read_text().strip(),
        args.slots,
        context=context,
        warmup=getattr(args, "warmup", False),
        mtp_drafts=mtp_drafts,
        no_auth=no_auth,
        auto_plan=auto_splits,
        metadata=metadata,
    )
    if auto_splits and session.model_profile is not None:
        import platform

        from ygaraty.compiler.gguf_planner import GIB, WorkerProfile

        from ygaraty.serving.diagnostics import _system_ram_gib

        local_mem = int((_system_ram_gib() or 16.0) * GIB * 0.75)
        local_bw = 150.0 if platform.system() == "Darwin" else 100.0
        worker_profiles = [
            WorkerProfile(
                memory_budget_bytes=local_mem,
                bandwidth_gb_s=local_bw,
                name=f"slot-{i}",
            )
            for i in range(args.workers)
        ]
        plan = session.plan_splits(worker_profiles)
        session.apply_plan(plan)
        bounds = list(plan.bounds)
    session.generation_defaults = dict(
        max_tokens=output_limit,
        prefill_pipeline=True,
        skip_prompt_projections=True,
        prefill_batch_size=32,
        verify_logits=False,
    )
    if args.save_config:
        save_config(
            SimpleNamespace(**dict(args.given, workspace=args.workspace)),
            "launch",
        )
    if args.prepare_only:
        prepared = dict(
            prepared=True,
            model="qwen4",
            workers=args.workers,
            splits=bounds,
            checkpoint=str(gguf.resolve()),
            workspace=str(args.workspace),
            keys=str(args.keys),
        )
        if args.json:
            return json.dumps(prepared)
        print(f"Prepared Qwen4 in {args.workspace}")
        return 0

    class HTTPServer(ThreadingHTTPServer):
        address_family = (
            socket.AF_INET6 if ":" in args.host else socket.AF_INET
        )

    stage("Server", f"Starting on port {args.port} · waiting for {args.workers} worker(s)")
    local_proc = None
    with HTTPServer((args.host, args.port), handler(session)) as http:
        if args.tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(*args.tls)
            http.socket = ctx.wrap_socket(
                http.socket, server_side=True, do_handshake_on_connect=False
            )
        app = SimpleNamespace(
            state=SimpleNamespace(session=LaunchStatus(session))
        )
        if getattr(args, "local_worker", False) and not args.prepare_only:
            origin = public_origin(args.public_url, args.host, args.port)
            contrib_key = (args.keys / "contributor.key").read_text().strip()
            invite_url = (
                origin
                + "/qwen4#"
                + urlencode(dict(family="qwen4", key=contrib_key))
            )
            env = dict(os.environ)
            if args.tls:
                env["YGARATY_LAN_CERT"] = str(args.tls[0])
            worker_cmd = [
                sys.executable,
                "-m",
                "ygaraty.backends.native.qwen4_contributor",
                invite_url,
                "--gguf",
                str(gguf.resolve()),
                "--backend",
                getattr(args, "backend", "auto"),
                "--slot",
                "0",
            ]
            drafter = getattr(args, "drafter", None) or (
                layout.dflash_dir if layout else None
            )
            if drafter and Path(drafter).is_dir():
                worker_cmd += ["--dflash", str(Path(drafter).resolve())]
            stage("Worker", f"Starting local GPU worker · {args.backend}")
            compact = getattr(args, "compact_run", False)
            if compact:
                env["YGARATY_COMPACT_RUN"] = "1"
            local_proc = subprocess.Popen(
                worker_cmd, env=env, start_new_session=True,
                stdout=subprocess.DEVNULL if compact else None,
            )
        try:
            asyncio.run(serve_launch(NativeServer(http, local_proc, session), app, args))
        except KeyboardInterrupt:
            pass
        finally:
            if local_proc is not None and local_proc.poll() is None:
                local_proc.terminate()
                try:
                    local_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    local_proc.kill()
    return 0
