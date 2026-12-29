"""Unified OpenAI-compatible & Chat UI HTTP serving adapter for native sessions.

Consolidates CORS, Bearer authentication, static `/chat` asset serving,
`/v1/models`, `/v1/status`, `/v1/session`, `/v1/local-sessions`, and
`/v1/chat/completions` (JSON + SSE streaming) across native engines
(Qwen4, Muse-Glimmer, Pascal-Mini-Base, and distributed runners).
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import json
import secrets
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from ygaraty.backend_contracts.models import SessionState
from ygaraty.backends.webgpu.browser_assets import (
    BROWSER_ROOT,
    CHAT_VENDOR,
    chat_origin,
)

CHAT_ASSETS = {
    **CHAT_VENDOR,
    "/sw.js": ("sw.js", "text/javascript"),
    "/chat": ("session_chat.html", "text/html"),
    "/public_chat.mjs": ("public_chat.mjs", "text/javascript"),
    "/session_stats_view.mjs": ("session_stats_view.mjs", "text/javascript"),
}
MAX_BODY = 2 << 20
MAX_MULTIMODAL_BODY = 32 << 20


def native_openai_handler(
    session: Any,
    *,
    worker_auth_prefix: str | None = None,
    extra_route: Callable[[Any, bool, str, bytes], Any] | None = None,
    socket_timeout: float | None = None,
    redirect_root: bool = True,
):
    """Build a `BaseHTTPRequestHandler` class for any native inference session."""

    def _model_id() -> str:
        return str(getattr(session, "model_id", "local"))

    def _generate_accepts_cancel() -> bool:
        try:
            sig = inspect.signature(session.generate)
            return "cancel_event" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    supports_cancel = _generate_accepts_cancel()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass  # Never log credentials or chat contents.

        def setup(self) -> None:
            super().setup()
            if socket_timeout is not None:
                self.connection.settimeout(socket_timeout)
            try:
                self.connection.setsockopt(
                    socket.IPPROTO_TCP, socket.TCP_NODELAY, 1
                )
            except OSError:
                pass

        def chat_cors(self) -> str | None:
            if getattr(session, "no_auth", False):
                return None
            origin = self.headers.get("Origin")
            path = urlsplit(self.path).path
            if chat_origin(path, origin):
                return origin
            return None

        def end_headers(self) -> None:
            if hasattr(self, "headers") and (origin := self.chat_cors()):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Authorization, Content-Type",
                )
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
            super().end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(204 if self.chat_cors() else 403)
            self.end_headers()

        def do_GET(self) -> None:
            self._handle(False)

        def do_POST(self) -> None:
            self._handle(True)

        def send(
            self,
            code: int,
            body: bytes = b"",
            headers: dict[str, Any] | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            hdrs = headers or {}
            if "Cache-Control" not in hdrs:
                self.send_header("Cache-Control", "no-store")
            for k, v in hdrs.items():
                self.send_header(k, str(v))
            self.end_headers()
            if body:
                self.wfile.write(body)
                self.wfile.flush()

        def sse_event(self, payload: str) -> None:
            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
            self.wfile.flush()

        def stream_chat(self, data: dict[str, Any]) -> None:
            completion_id = "chatcmpl-" + secrets.token_hex(8)
            created = int(time.time())
            model_name = _model_id()
            cancel_event = threading.Event()

            def chunk(delta: dict[str, Any], reason: str | None = None) -> None:
                event = {
                    "id": completion_id,
                    "created": created,
                    "model": model_name,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": delta, "finish_reason": reason}
                    ],
                }
                self.sse_event(json.dumps(event))

            def emit(text: str) -> None:
                try:
                    if not self.streaming:
                        self.send_response(200)
                        self.send_header(
                            "Content-Type", "text/event-stream; charset=utf-8"
                        )
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.streaming = self.close_connection = True
                        chunk({"role": "assistant"})
                    if text:
                        chunk({"content": text})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    cancel_event.set()

            if supports_cancel:
                result = session.generate(
                    data, on_text=emit, cancel_event=cancel_event
                )
            else:
                result = session.generate(data, on_text=emit)
            if cancel_event.is_set():
                return
            emit("")
            choice0 = result["choices"][0]
            tcs = choice0.get("message", {}).get("tool_calls")
            if tcs:
                chunk(
                    {
                        "tool_calls": [
                            {"index": i, **tc} for i, tc in enumerate(tcs)
                        ]
                    }
                )
            chunk({}, choice0["finish_reason"])
            if data.get("stream_options", {}).get("include_usage"):
                stats = result.get("ygaraty") or {}
                self.sse_event(
                    json.dumps(
                        {
                            "id": completion_id,
                            "created": created,
                            "model": model_name,
                            "object": "chat.completion.chunk",
                            "choices": [],
                            "usage": result["usage"],
                            "ygaraty": {
                                k: stats[k]
                                for k in (
                                    "generated",
                                    "resumedConversationTokens",
                                )
                                if k in stats
                            },
                        }
                    )
                )
            self.sse_event("[DONE]")

        def _handle(self, post: bool) -> None:
            self.streaming = False
            try:
                path = urlsplit(self.path).path
                if redirect_root and not post and path in ("/", "/index.html"):
                    return self.send(302, b"", {"Location": "/chat"})
                if not post and path == "/health":
                    payload: dict[str, Any] = {
                        "ok": True,
                        "status": "ok",
                        "model": _model_id(),
                    }
                    if hasattr(session, "stage_info"):
                        payload["stages"] = session.stage_info
                    return self.send(
                        200,
                        json.dumps(payload).encode("utf-8"),
                        {"Content-Type": "application/json"},
                    )
                if not post and path in CHAT_ASSETS:
                    name, mime = CHAT_ASSETS[path]
                    return self.send(
                        200,
                        BROWSER_ROOT.joinpath(name).read_bytes(),
                        {
                            "Content-Type": (
                                mime
                                if mime.startswith("font/")
                                or mime.startswith("image/")
                                else mime + "; charset=utf-8"
                            ),
                            "Cache-Control": "no-cache",
                            "Referrer-Policy": "no-referrer",
                            "X-Content-Type-Options": "nosniff",
                            "X-Frame-Options": "DENY",
                        },
                    )
                is_worker = bool(
                    worker_auth_prefix and path.startswith(worker_auth_prefix)
                )
                if is_worker or not getattr(session, "no_auth", False):
                    expected_key = (
                        session.key if is_worker else session.api_key
                    )
                    if not hmac.compare_digest(
                        self.headers.get("Authorization", ""),
                        "Bearer " + expected_key,
                    ):
                        self.close_connection = True
                        return self.send(401, b"", {"Connection": "close"})
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("Chunked requests are unsupported")
                size = int(self.headers.get("Content-Length", "0"))
                max_body = (
                    MAX_MULTIMODAL_BODY
                    if post
                    and path == "/v1/chat/completions"
                    and getattr(session, "mmproj_path", None) is not None
                    else MAX_BODY
                )
                if not 0 <= size <= max_body:
                    raise ValueError("Request too large")
                body = self.rfile.read(size) if size else b""
                if len(body) != size:
                    raise ValueError("Truncated body")

                if path == "/v1/local-sessions" and not post:
                    from ygaraty.serving import daemon

                    if getattr(session, "no_auth", False):
                        return self.send(403)
                    result = daemon.local_sessions(
                        self.headers.get("Host"), self.client_address[0]
                    )
                elif path == "/v1/status" and not post:
                    result = session.status()
                    details = session.chat_status()["details"]
                    for k in (
                        "stats",
                        "slots",
                        "context_tokens",
                        "network",
                        "modalities",
                    ):
                        if k in details:
                            result[k] = details[k]
                elif path == "/v1/session" and not post:
                    result = session.chat_status()
                elif path == "/v1/models" and not post:
                    result = {
                        "object": "list",
                        "data": [
                            {
                                "id": _model_id(),
                                "object": "model",
                                "owned_by": "local",
                                "modalities": getattr(
                                    session, "modalities", ["text"]
                                ),
                            }
                        ],
                    }
                elif path == "/v1/chat/completions" and post:
                    data = json.loads(body.decode("utf-8"))
                    if isinstance(data, dict) and data.get("stream") is True:
                        return self.stream_chat(data)
                    result = session.generate(data)
                elif extra_route is not None:
                    handled = extra_route(self, post, path, body)
                    if handled is None:
                        return
                    result = handled
                else:
                    return self.send(404)

                self.send(
                    200,
                    json.dumps(result).encode("utf-8"),
                    {
                        "Content-Type": "application/json",
                        "Cache-Control": "no-store",
                    },
                )
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as error:
                self.close_connection = True
                if self.streaming:
                    self.sse_event(
                        json.dumps({"error": {"message": str(error)}})
                    )
                    return
                code = (
                    409
                    if isinstance(error, (RuntimeError, TimeoutError))
                    else 400
                )
                self.send(
                    code,
                    json.dumps({"error": {"message": str(error)}}).encode(
                        "utf-8"
                    ),
                    {"Content-Type": "application/json"},
                )

    return Handler


class SingleWorkerLaunchStatus:
    """Minimal `backend_contracts`-compatible status view for local native sessions."""

    def __init__(self, session: Any) -> None:
        self.session = session
        self.engine = self

    def snapshot(self) -> Any:
        return SimpleNamespace(state=SessionState.READY)

    def status(self) -> dict[str, Any]:
        return {
            "network": "one worker, no links",
            "roster": {
                "required": 1,
                "contributors": [
                    {"assignment": {"stage": "A"}, "state": "active"}
                ],
            },
        }


class AsyncNativeHttpServer:
    """Async adapter over `ThreadingHTTPServer` for `serve_launch()`."""

    def __init__(self, http: ThreadingHTTPServer) -> None:
        self.http = http
        self.started = False
        self.should_exit = False

    async def serve(self) -> None:
        self.http.timeout = 0.2
        self.started = True
        while not self.should_exit:
            await asyncio.to_thread(self.http.handle_request)
