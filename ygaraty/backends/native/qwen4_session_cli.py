"""HTTP handler, CLI parser, session loader, and HTTPS server entry points for Qwen4."""

from __future__ import annotations

import json
import math
import ssl
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .qwen4_slots import manifest_identity, model_identity


def handler(session):
    from ygaraty.serving.native_http import native_openai_handler

    if not hasattr(session, "model_id"):
        session.model_id = "qwen4"

    def _qwen4_extra_route(req_handler, post, path, body):
        if path == "/qwen4/join" and post:
            return session.join(json.loads(body))
        if path.startswith("/qwen4/stage-image/") and not post:
            raw_slot = path[len("/qwen4/stage-image/") :]
            if not raw_slot.isdigit():
                raise ValueError("Invalid slot index")
            qs = parse_qs(urlsplit(req_handler.path).query)
            target = (qs.get("target") or ["portable"])[0]
            return session.stage_image(int(raw_slot), target=target)
        if path in ("/qwen4/ready", "/qwen4/leave", "/qwen4/exchange") and post:
            slot = session.find(req_handler.headers.get("X-Worker", ""))
            if path == "/qwen4/ready":
                slot.ready = True
                session.maybe_start_warmup()
                return dict(ok=True)
            if path == "/qwen4/leave":
                with slot.condition:
                    slot.failed = True
                    slot.condition.notify_all()
                return dict(ok=True)
            task_id = int(req_handler.headers.get("X-Task", "0"))
            elapsed = float(req_handler.headers.get("X-Seconds", "0"))
            digest = req_handler.headers.get("X-Logits-SHA256", "")
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Invalid timing")
            if digest and (
                len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError("Invalid logits digest")
            peak = int(req_handler.headers.get("X-GPU-Peak-Bytes", "0"))
            if not 0 <= peak < 2**53:
                raise ValueError("Invalid GPU memory high-water mark")
            slot.gpu_peak_bytes = max(slot.gpu_peak_bytes, peak)
            task = slot.exchange(task_id, body, elapsed, digest)
            if task is None:
                req_handler.send(204)
                return None
            number, operation, position, payload = task
            req_handler.send(
                200,
                payload,
                {
                    "X-Task": number,
                    "X-Operation": operation,
                    "X-Position": position,
                },
            )
            return None
        req_handler.send(404)
        return None

    return native_openai_handler(
        session,
        worker_auth_prefix="/qwen4/",
        extra_route=_qwen4_extra_route,
        socket_timeout=150,
        redirect_root=False,
    )


def add_parser(commands):
    p = commands.add_parser(
        "serve", help="Experimental Qwen4 native contributor session"
    )
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--num-workers", type=int, choices=(1, 2), required=True)
    p.add_argument("--max-chats", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--split", type=int, default=28)
    p.add_argument("--bind", required=True)
    p.add_argument("--port", type=int, default=18876)
    p.add_argument("--cert", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--auth-file", type=Path, required=True)
    p.add_argument("--api-key-file", type=Path, required=True)
    return p


def remote_inputs(metadata):
    """Decode a trusted SSH snapshot without opening any worker paths."""
    from ..webgpu.checkpoints.gguf_remote import Header
    from ..webgpu.checkpoints.qwen4_tokenizer import TextTokenizer

    try:
        manifest = metadata["manifest"]
        hashes = metadata["shards"]
        vocab = metadata["vocab"]
        if (
            metadata["version"] != 1
            or set(manifest) != {"config", "tensors", "ngram"}
            or manifest["config"]["layers"] != 40
            or manifest["tensors"]["token_embd.weight"]["shape"][0] != 248320
            or not isinstance(hashes, list)
            or not hashes
            or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in hashes)
            or not isinstance(vocab["tokenizer.ggml.tokens"], list)
        ):
            raise ValueError
        tokenizer = TextTokenizer(Header(version=3, metadata=vocab))
        return manifest, manifest_identity(manifest, hashes), tokenizer
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid Qwen4 metadata from SSH worker") from error


def load_session(
    gguf,
    workers,
    split,
    key,
    api_key,
    max_chats,
    context=None,
    *,
    warmup=False,
    mtp_drafts=1,
    no_auth=False,
    auto_plan=False,
    metadata=None,
):
    from ..webgpu.checkpoints.qwen4_gguf import Model
    from ..webgpu.checkpoints.qwen4_tokenizer import TextTokenizer
    from .qwen4_session import Session

    if min(len(key), len(api_key)) < 32 or key == api_key:
        raise ValueError(
            "Use distinct contributor and API keys of 32+ characters"
        )
    if metadata is not None:
        if gguf is not None or workers != 1:
            raise ValueError("SSH metadata requires one remote Qwen4 worker")
        manifest, identity, tokenizer = remote_inputs(metadata)
    else:
        with Model(gguf) as model:
            manifest = model.manifest()
        identity = model_identity(manifest)
        tokenizer = TextTokenizer.from_gguf(gguf)
    if context is not None:
        if not isinstance(context, int) or not 1 <= context <= 131072:
            raise ValueError("Context must be between 1 and 131072")
        manifest["config"]["context"] = context
    return Session(
        manifest,
        identity,
        tokenizer,
        workers,
        split,
        key,
        api_key,
        max_chats,
        warmup=warmup,
        mtp_drafts=mtp_drafts,
        no_auth=no_auth,
        auto_plan=auto_plan,
    )


def serve(args):
    key, api_key = (
        p.read_text().strip() for p in (args.auth_file, args.api_key_file)
    )
    session = load_session(
        args.gguf, args.num_workers, args.split, key, api_key, args.max_chats
    )
    server = ThreadingHTTPServer((args.bind, args.port), handler(session))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(args.cert, args.key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print(
        f"Qwen4 session: https://{args.bind}:{args.port}/qwen4#family=qwen4&key={key}",
        flush=True,
    )
    print(
        f"Up to {args.max_chats} concurrent chats, greedy text; contributors need local GGUF weights.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
