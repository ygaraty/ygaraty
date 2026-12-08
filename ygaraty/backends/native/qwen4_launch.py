"""Native Qwen4 sessions with the standard launch links and chat clients."""

import asyncio
import json
import os
import socket
import ssl
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from ygaraty.backend_contracts.models import SessionState

from ..webgpu.lan import check_address, lan_address, lan_certificate
from ..webgpu.launch import public_origin
from ..webgpu.sharing import serve_launch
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

    def __init__(self, http):
        self.http = http
        self.started = self.should_exit = False

    async def serve(self):
        self.http.timeout = 0.2
        self.started = True
        while not self.should_exit:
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
        from ..webgpu.launch_screen import STAGES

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


def run(args):
    from ..webgpu.cli import ensure_keys
    from ..webgpu.config import save_config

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
    if args.splits is not None:
        bounds = [int(x) for x in args.splits.split(",")]
    if (
        len(bounds) != args.workers + 1
        or bounds[0] != 0
        or bounds[-1] != 40
        or any(a >= b for a, b in zip(bounds, bounds[1:]))
    ):
        raise ValueError(
            "Qwen4 --splits must span 0 to 40 with one interval per worker"
        )
    gguf = args.checkpoint
    if gguf and gguf.is_dir():
        gguf = gguf / (SHARD if args.gguf == "model.gguf" else args.gguf)
    if gguf is None:
        gguf = (
            Path(args.gguf)
            if args.gguf != "model.gguf"
            else Path.home()
            / ".cache/ygaraty/models/qwen4-35b-a3b"
            / REVISION
            / SHARD
        )
    if not gguf.is_file():
        raise ValueError(
            f"Missing Qwen4 checkpoint {gguf}. "
            "Pass --checkpoint FIRST_SHARD.gguf"
        )
    args.workspace = (
        args.workspace
        or Path(os.environ.get("YGARATY_WORKSPACE_ROOT", "runs"))
        / "qwen4"
        / f"{args.workers}-workers"
    ).resolve()
    args.keys = args.workspace / "keys"
    args.native_qwen4 = True
    args.context = context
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
        address = (
            (lan_address() if args.lan == "auto" else check_address(args.lan))
            if args.lan
            else "127.0.0.1"
        )
        if args.lan:
            args.host = address
        elif args.host not in ("127.0.0.1", "localhost"):
            raise ValueError("Use --lan ADDRESS to serve Qwen4 on the network")
        host = f"[{address}]" if ":" in address else address
        args.public_url = f"https://{host}:{args.port}"
        args.tls = lan_certificate(args.workspace / ".lan", address)
    if args.share and args.host not in ("127.0.0.1", "localhost"):
        raise ValueError("Use a loopback --host for the public Qwen4 tunnel")
    ensure_keys(args.keys)
    session = load_session(
        gguf,
        args.workers,
        bounds[1],
        (args.keys / "contributor.key").read_text().strip(),
        (args.keys / "owner.key").read_text().strip(),
        args.slots,
        context=context,
        warmup=getattr(args, "warmup", False),
        mtp_drafts=getattr(args, "mtp_drafts", 1),
    )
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
        try:
            asyncio.run(serve_launch(NativeServer(http), app, args))
        except KeyboardInterrupt:
            pass
    return 0
