"""HTTP transport handlers for Qwen/WebGPU sessions (`session_get`, `session_post`, `handler`)."""

from __future__ import annotations

import json
import queue
import secrets
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from ygaraty.backends.webgpu import browser_assets
from ygaraty.inference_support.http import reply, stream

from .chat_contract import validate_conversation_id
from .protocol_signaling import (
    ROUTE_BYTES,
    SDP_BYTES,
    BoundedMailbox,
    SendBusy,
    SignalRejected,
    recv_wait_seconds,
)

STATIC = Path(browser_assets.__file__).resolve().with_name("browser")
PAGE = "qwen35_contributor.mjs"
MODULES = {
    "chat_slots.mjs",
    "contributor_network.mjs",
    "contributor_loading.mjs",
    "spaces_download.mjs",
    PAGE,
    "qwen35_gpu.mjs",
    "dense_gpu.mjs",
    "kolibri_gpu.mjs",
    "inference_plan.mjs",
    "inference_schema.mjs",
    "inference_contracts.mjs",
    "inference_layout.mjs",
    "speculative.mjs",
    "qwen35_peer.mjs",
    "webgpu_kernels.mjs",
}
DONE_BYTES = 4 << 20
JOIN_PAGE = (STATIC / "session_contributor.html").read_text()
CHAT_PAGE = (STATIC / "session_chat.html").read_text()


def authorized(h, session, query):
    key = h.headers.get("X-Key") or query.get("key", [""])[0]
    return secrets.compare_digest(key, session.key)


def respond(h, *args, **kwargs):
    """`h.reply` where the handler has one (this module's server, test doubles), else `reply`."""
    method = getattr(h, "reply", None)
    return (
        method(*args, **kwargs)
        if callable(method)
        else reply(h, *args, **kwargs)
    )


def session_get(h, session, path, query):
    """A GET on one session; `path` is relative to the session."""
    if path == "/":
        return respond(h, 200, JOIN_PAGE, "text/html; charset=utf-8")
    if path == "/coordinator":
        return respond(
            h,
            200,
            (STATIC / "session_coordinator.html").read_text(),
            "text/html; charset=utf-8",
        )
    if path == "/chat":
        return respond(h, 200, CHAT_PAGE, "text/html; charset=utf-8")
    if path == "/vendor/ygaraty-symbol.svg":
        return respond(
            h,
            200,
            (STATIC / "vendor" / "ygaraty-symbol.svg").read_bytes(),
            "image/svg+xml",
        )
    if path in ("/favicon.png", "/vendor/favicon.png"):
        return respond(
            h, 200, (STATIC / "vendor" / "favicon.png").read_bytes(), "image/png"
        )
    if path in (
        "/brand.css",
        "/training.css",
        "/session_chat.mjs",
        "/session_coordinator.mjs",
    ):
        return respond(
            h,
            200,
            (STATIC / path[1:]).read_bytes(),
            "text/css" if path.endswith(".css") else "text/javascript",
        )
    if path[1:] in MODULES:
        return respond(
            h, 200, (STATIC / path[1:]).read_bytes(), "text/javascript"
        )
    if not authorized(h, session, query):
        return respond(h, 403, {"error": "missing or wrong session key"})
    if path.startswith("/f/"):
        name = path[3:]
        if name in session.test_files:
            return respond(
                h, 200, session.test_files[name], "application/octet-stream"
            )
        if name in session.files:
            if getattr(session, "storage", None):
                return respond(
                    h,
                    409,
                    {
                        "error": "Use the scoped download URL endpoint for Spaces pieces"
                    },
                )
            source, offset, length = session.files[name]
            h.send_response(200)
            h.send_header("Content-Type", "application/octet-stream")
            h.send_header("Content-Length", str(length))
            h.end_headers()
            with open(source, "rb") as handle:
                handle.seek(offset)
                left = length
                while left and (block := handle.read(min(1 << 20, left))):
                    h.wfile.write(block)
                    left -= len(block)
            return None
        return respond(h, 404, {"error": name})
    if path.startswith("/api/recv/"):
        if getattr(session, "state", None) == "cancelled":
            return respond(h, 410, {"error": "session stopped"})
        cid = path.rsplit("/", 1)[1]
        c = session.contributors.get(cid)
        if c is None or c.get("stage") is None:
            return respond(h, 404, {"error": "no stage"})
        k = c["stage"]
        ack = int(query["ack"][0]) if "ack" in query else None
        handed = session.handed[k]
        if ack is not None and handed is not None and ack < handed[0]:
            seq, items = handed
            meta = [[kind, m, len(d)] for kind, m, d in items]
            return respond(
                h,
                200,
                b"".join(d for _, _, d in items),
                "application/octet-stream",
                (
                    ("X-Kind", "bundle"),
                    ("X-Meta", json.dumps(meta)),
                    ("X-Seq", str(seq)),
                ),
            )
        box = session.inbox[k]
        try:
            first = box.get(timeout=recv_wait_seconds())
        except queue.Empty:
            return respond(h, 204)
        if "all" not in query:
            kind, meta, data = first
            return respond(
                h,
                200,
                data,
                "application/octet-stream",
                (("X-Kind", kind), ("X-Meta", json.dumps(meta))),
            )
        items = [first]
        batch_bytes = BoundedMailbox.item_size(first)
        for _ in range(min(box.qsize(), 255)):
            if batch_bytes >= 32 * 1024 * 1024:
                break
            try:
                item = box.get_nowait()
            except queue.Empty:
                break
            items.append(item)
            batch_bytes += BoundedMailbox.item_size(item)
        seq = (handed[0] if handed else 0) + 1
        if ack is not None:
            session.handed[k] = (seq, items)
        meta = [[kind, m, len(d)] for kind, m, d in items]
        return respond(
            h,
            200,
            b"".join(d for _, _, d in items),
            "application/octet-stream",
            (
                ("X-Kind", "bundle"),
                ("X-Meta", json.dumps(meta)),
                ("X-Seq", str(seq)),
            ),
        )
    if path.startswith("/api/signal/"):
        cid = path.rsplit("/", 1)[1]
        if (
            cid not in session.contributors
            or session.contributors[cid].get("stage") is None
        ):
            return respond(h, 404, {"error": "no stage"})
        return respond(h, 200, session.signals_for(cid))
    if path == "/api/status":
        return respond(h, 200, session.status())
    if path.startswith("/api/download/"):
        name = unquote(path.removeprefix("/api/download/"))
        try:
            return respond(h, 200, session.download(name))
        except (AttributeError, ValueError):
            return respond(h, 404, {"error": "no remote piece"})
    return respond(h, 404, {"error": path})


def session_post(h, session, path, query, data):
    """A POST on one session (`path` relative to it, `data` the raw body)."""
    if not authorized(h, session, query):
        return respond(h, 403, {"error": "missing or wrong session key"})
    parts = path.split("/")
    try:
        if (
            len(parts) > 2
            and parts[2] in {"join", "ready", "host", "heartbeat", "error"}
            and len(data) > 32768
        ):
            raise SignalRejected(413, "Contributor metadata exceeds 32 KiB")
        if len(parts) > 2 and parts[2] == "done" and len(data) > DONE_BYTES:
            raise SignalRejected(
                413, f"Contributor report exceeds {DONE_BYTES >> 20} MiB"
            )
        if path == "/api/join":
            return respond(
                h, 200, session.join(json.loads(data), h.client_address[0])
            )
        if path == "/api/chat":
            request = json.loads(data or b"{}")
            return stream(
                h,
                session,
                session.chat(
                    str(request.get("message", "")).strip(),
                    bool(request.get("reset")),
                    cancel_event=getattr(h, "cancelled", None),
                    direct_lease=request.get("direct_lease"),
                    conversation_id=validate_conversation_id(
                        request.get("conversation_id", "legacy-browser")
                    ),
                ),
            )
        if path.startswith("/api/host/"):
            session.hosts[parts[3]] = json.loads(data)
            return respond(h, 200, {})
        if len(parts) < 3 or parts[1] != "api":
            return respond(h, 404, {"error": path})
        cid = parts[3] if len(parts) > 3 else ""
        if parts[2] == "error":
            session.fail(cid, data.decode(errors="replace"))
            return respond(h, 200, {})
        if cid not in session.contributors:
            return respond(h, 404, {"error": "unknown contributor"})
        if parts[2] == "heartbeat":
            session.expire_contributors()
            if not session.heartbeat(cid):
                return respond(
                    h,
                    410,
                    {
                        "error": "reservation ended: this browser's slot was given away; reload to rejoin"
                    },
                )
            session.note_progress(cid, data)
            return respond(
                h, 200, {"roster": session.contributor_roster().snapshot()}
            )
        if parts[2] == "leave":
            session.leave(cid)
            return respond(h, 200, {})
        if parts[2] == "blob":
            session.store_blob(cid, parts[4], data)
            return respond(h, 200, {})
        if parts[2] == "selftest":
            return respond(h, 200, session.check(cid))
        if parts[2] == "ready":
            session.ready(cid, json.loads(data))
            return respond(h, 200, {})
        if parts[2] == "send":
            delay = (getattr(session.args, "send_delay", 0) or 0) / 2e3
            if delay:
                time.sleep(delay)
            meta = json.loads(query.get("meta", ["{}"])[0])
            session.send(
                cid,
                query["kind"][0],
                meta,
                data,
                int(query["n"][0]) if "n" in query else None,
            )
            if delay:
                time.sleep(delay)
            if meta.get("local_feedback") and meta.get("direct") and query["kind"] == ["token"]:
                chats = getattr(session, "concurrent_chat", None)
                if chats is None:
                    return respond(h, 200, {"continue": False})
                with chats.lock:
                    turn = chats.current(meta)
                    more = bool(turn and not turn["complete"] and meta.get("epoch") == session.epoch)
                return respond(h, 200, {"continue": more})
            return respond(h, 200, {})
        if parts[2] == "done":
            session.done(cid, json.loads(data))
            return respond(h, 200, {})
        if parts[2] == "signal":
            if len(data) > SDP_BYTES + 1024:
                return respond(h, 413, {"error": "signal too large"})
            return respond(h, 200, session.signal(cid, json.loads(data)) or {})
        if parts[2] == "route":
            if len(data) > ROUTE_BYTES:
                return respond(h, 413, {"error": "route stats too large"})
            session.note_route(cid, json.loads(data))
            return respond(h, 200, {})
    except SendBusy as error:
        return respond(
            h, error.status, {"error": str(error), "retry": True}, extra=(("Retry-After", "0"),)
        )
    except SignalRejected as error:
        return respond(h, error.status, {"error": str(error)})
    except Exception as error:
        session.say(f"error handling {path}: {error!r}")
        return respond(h, 500, {"error": repr(error)})
    return respond(h, 404, {"error": path})


def handler(session):
    """A server for one session at / (tests and lightweight fixtures)."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def reply(self, code, body=b"", mime="application/json", extra=()):
            return reply(self, code, body, mime, extra)

        def do_GET(self):
            url = urlparse(self.path)
            return session_get(self, session, url.path, parse_qs(url.query))

        def do_POST(self):
            url = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            return session_post(
                self,
                session,
                url.path,
                parse_qs(url.query),
                self.rfile.read(n) if n else b"",
            )

    return Handler
