"""WebRTC signaling validation, route stats sanitization, and bounded stage mailboxes."""

from __future__ import annotations

import json
import os
import queue
import time

# Signaling limits (user_webrtc.md, section 4).
SIGNAL_QUEUE = 256  # waiting signals per contributor
SIGNAL_RATE, SIGNAL_BURST = (
    20.0,
    40.0,
)  # signals per second per contributor, token bucket
SDP_BYTES, CANDIDATE_BYTES = 16 * 1024, 512
ROUTE_BYTES = 8 * 1024
CANDIDATE_TYPES = {"host", "srflx", "prflx", "relay"}
LINK_STATES = {
    "new",
    "connecting",
    "connected",
    "disconnected",
    "failed",
    "closed",
}
WAKE_SIGNAL = object()  # wakes a signaling long poll; filtered, never sent
REPORTED_BACKENDS = {
    "direct Metal",
    "Vulkan",
    "wgpu-native",
    "Browser WebGPU",
    "Deno WebGPU",
    "Node WebGPU",
    "Kyse Metal",
    "Metal",
    "OpenCL",
    "NumPy CPU",
    "CuPy CUDA",
}


class SignalRejected(Exception):
    """A signaling message refused, with the HTTP status for the page."""

    def __init__(self, status, text):
        super().__init__(text)
        self.status = status


class SendBusy(SignalRejected):
    """WS-51: the next stage's mailbox stayed full; the contributor sends the same numbered call again."""

    def __init__(self):
        super().__init__(429, "next stage busy; retry this send")


def neighbours(stage, stages):
    """The stages a stage links to directly: the next, the previous, and (last, first) for tokens."""
    return {(stage + 1) % stages, (stage - 1) % stages} - {stage}


def relay_only(candidate):
    """A private session's candidate line: TURN relay candidates only, and without the related address
    (`raddr`, the browser's own public address as the TURN server saw it), so peers learn no contributor's
    address. None: drop it."""
    words = candidate.split()
    try:
        if words[words.index("typ") + 1] != "relay":
            return None
    except (ValueError, IndexError):
        return None
    for key, blank in (("raddr", "0.0.0.0"), ("rport", "0")):
        if key in words and words.index(key) + 1 < len(words):
            words[words.index(key) + 1] = blank
    return " ".join(words)


def private_sdp(sdp):
    """An SDP with only relay candidates, their related addresses blanked (see `relay_only`)."""
    lines = []
    for line in sdp.split("\r\n"):
        if line.startswith("a=candidate:"):
            kept = relay_only(line[2:])
            if kept is None:
                continue
            line = "a=" + kept
        lines.append(line)
    return "\r\n".join(lines)


def clean_signal(data, sender, to, private=False):
    """A signaling message re-built from its allowed fields only: an SDP offer (from the lower stage of the
    pair) or answer, or one ICE candidate. `private`: relay candidates only, without related addresses."""
    if not isinstance(data, dict) or len(data) != 1:
        raise SignalRejected(400, "a signal is one sdp or one candidate")
    if "sdp" in data:
        sdp = data["sdp"]
        if (
            not isinstance(sdp, dict)
            or set(sdp) != {"type", "sdp"}
            or sdp["type"] not in ("offer", "answer")
            or not isinstance(sdp["sdp"], str)
            or len(sdp["sdp"]) > SDP_BYTES
        ):
            raise SignalRejected(400, "malformed sdp")
        if (sdp["type"] == "offer") != (sender < to):
            raise SignalRejected(
                403, "the lower stage of a pair makes the offer"
            )
        return {
            "sdp": {
                "type": sdp["type"],
                "sdp": private_sdp(sdp["sdp"]) if private else sdp["sdp"],
            }
        }
    if "candidate" in data:
        c = data["candidate"]
        if (
            not isinstance(c, dict)
            or not set(c)
            <= {"candidate", "sdpMid", "sdpMLineIndex", "usernameFragment"}
            or not isinstance(c.get("candidate"), str)
            or len(c["candidate"]) > CANDIDATE_BYTES
            or not isinstance(c.get("sdpMid"), (str, type(None)))
            or len(c.get("sdpMid") or "") > 32
            or not (
                c.get("sdpMLineIndex") is None
                or (
                    type(c["sdpMLineIndex"]) is int
                    and 0 <= c["sdpMLineIndex"] < 16
                )
            )
            or not isinstance(c.get("usernameFragment"), (str, type(None)))
            or len(c.get("usernameFragment") or "") > 256
        ):
            raise SignalRejected(400, "malformed candidate")
        out = {
            k: c[k]
            for k in (
                "candidate",
                "sdpMid",
                "sdpMLineIndex",
                "usernameFragment",
            )
            if k in c
        }
        if (
            private and out["candidate"]
        ):  # an empty candidate ends gathering and passes as it is
            out["candidate"] = relay_only(out["candidate"])
            if out["candidate"] is None:
                raise SignalRejected(
                    403, "a private session takes TURN relay candidates only"
                )
        return {"candidate": out}
    raise SignalRejected(400, "a signal is one sdp or one candidate")


def clean_links(links, stages, chat=False):
    """A stage's WebRTC link stats, kept to the documented fields: candidate types, protocol, round trip and
    byte and message counts, never addresses or free text. `chat`: the stage's link to the chat browser
    (peer -1), not its links to other stages."""
    if not isinstance(links, list) or len(links) > 2:
        raise ValueError("route: at most two links")
    out = []
    for link in links:
        if not isinstance(link, dict):
            raise ValueError("route: a link is an object")
        entry = {}
        if type(link.get("peer")) is int and (
            link["peer"] == -1 if chat else 0 <= link["peer"] < stages
        ):
            entry["peer"] = link["peer"]
        for key in ("open", "rejected"):
            if isinstance(link.get(key), bool):
                entry[key] = link[key]
        for key, allowed in (
            ("state", LINK_STATES),
            ("local", CANDIDATE_TYPES),
            ("remote", CANDIDATE_TYPES),
            ("protocol", {"udp", "tcp"}),
            ("relayProtocol", {"udp", "tcp", "tls"}),
        ):
            if link.get(key) in allowed:
                entry[key] = link[key]
        if link.get("dropped") in (
            "late",
            "stalled",
            "disconnected",
            "failed",
            "other",
        ):
            entry["dropped"] = link["dropped"]
        for key in (
            "bytesSent",
            "bytesReceived",
            "messagesSent",
            "messagesReceived",
            "relinks",
            "openedMs",
        ):
            if type(link.get(key)) is int and 0 <= link[key] < 2**53:
                entry[key] = link[key]
        if (
            isinstance(link.get("rttMs"), (int, float))
            and not isinstance(link["rttMs"], bool)
            and 0 <= link["rttMs"] < 1e6
        ):
            entry["rttMs"] = round(float(link["rttMs"]), 2)
        if "statsError" in link:
            entry["statsError"] = True
        out.append(entry)
    return out


def clean_route(route, stages):
    """The route stats in a `done` report: {atStart, atEnd, hiddenBytesSent, chat}, cleaned like /api/route.
    `chat` is the direct chat link of a first or last stage (DO-51), the only link of a one-stage session."""
    if route is None:
        return None
    if not isinstance(route, dict):
        return {"invalid": True}
    try:
        out = {
            k: clean_links(route[k], stages)
            for k in ("atStart", "atEnd")
            if route.get(k) is not None
        }
        if route.get("chat") is not None:
            out["chat"] = clean_links(route["chat"], stages, chat=True)
    except ValueError:
        return {"invalid": True}
    if (
        type(route.get("hiddenBytesSent")) is int
        and route["hiddenBytesSent"] >= 0
    ):
        out["hiddenBytesSent"] = route["hiddenBytesSent"]
    return out


class BoundedMailbox(queue.Queue):
    """Per-stage backlog, including metadata. Rejects rather than blocking coordinator threads."""

    def __init__(self, max_bytes=32 * 1024 * 1024, max_items=256):
        super().__init__(maxsize=max_items)
        self.max_bytes = max_bytes
        self.pending_bytes = 0
        self.peak_bytes = 0  # WS-51 evidence: the most this mailbox held
        self.waits = 0  # sends that had to wait for room

    @staticmethod
    def item_size(item):
        return (
            len(item[2])
            + len(json.dumps(item[1]).encode())
            + len(item[0])
            + 64
        )

    def room(self, size, items=1):
        """Whether `items` more items of `size` bytes in all fit. Call with `not_full` held."""
        if self._qsize() == 0:
            return True
        return (
            self._qsize() + items <= self.maxsize
            and self.pending_bytes + size <= self.max_bytes
        )

    def wait_room(self, size, items=1, timeout=5.0):
        """WS-51 backpressure: wait until the receiver has read enough for `items` items of `size` bytes."""
        deadline = time.monotonic() + timeout
        with self.not_full:
            if not self.room(size, items):
                self.waits += 1
            while not self.room(size, items):
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self.not_full.wait(left)
            return True

    def put(self, item, block=True, timeout=None):
        size = self.item_size(item)
        with self.not_full:
            if not self.room(size):
                raise SignalRejected(
                    429,
                    "Stage mailbox capacity reached; reconnect the contributor",
                )
            self._put((size, item))
            self.pending_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.pending_bytes)
            self.unfinished_tasks += 1
            self.not_empty.notify()

    def _get(self):
        size, item = super()._get()
        self.pending_bytes -= size
        return item


def mailbox_calls():
    """WS-51: the relay mailbox holds this many of the largest hand-off calls (YGARATY_MAILBOX_CALLS)."""
    value = int(os.environ.get("YGARATY_MAILBOX_CALLS", "4"))
    if value < 0:
        raise ValueError("YGARATY_MAILBOX_CALLS must be 0 or more")
    return value


def mailbox_bytes(stage):
    """A stage's relay mailbox size in bytes."""
    try:
        fixture, manifest = stage["fixture"], stage["manifest"]
        calls = -(-fixture.get("max_positions", 4096) // fixture.get("max_tokens", 64)) + 8
        plan = manifest.get("plan") or {}
        width = (manifest.get("config") or {}).get("hidden", 0) * max(1, plan.get("input_vectors") or 1)
        call = fixture.get("max_tokens", 64) * width * (4 if fixture.get("wire") == "f32" else 2)
    except (AttributeError, KeyError, TypeError):
        call = 0
    window = mailbox_calls()
    if window and call:
        return window * call
    return max(32 * 1024 * 1024, calls * call)


def recv_wait_seconds():
    """How long a contributor's `recv` waits for a message before returning 204 (default 20 s)."""
    value = os.environ.get("YGARATY_RECV_WAIT_MS")
    if not value:
        return 20.0
    return min(20.0, max(0.02, float(value) / 1000))
