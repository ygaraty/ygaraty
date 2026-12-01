"""Test-only coordinator entry point. Hold the recovery worker's first report outside engine locks."""
import json
import os
import time
from pathlib import Path

from ygaraty.backends.webgpu._legacy import qwen_protocol
from ygaraty.backends.webgpu._legacy.conversations import Conversations
from ygaraty.cli import main

work = Path(os.environ["RELAY_TEST_DIR"])
original_join = qwen_protocol.SessionProtocol.join
original_post = qwen_protocol.session_post
original_token = Conversations.token


def join(self, body, peer, **kwargs):
    if (work / "oversized-context").exists():
        fixture = self.stages[0]["fixture"]
        original = fixture["max_positions"]
        try:
            # Exercise a device/image limit without allocating a giant KV cache.
            fixture["max_positions"] = 2**31 - 1
            reply = original_join(self, body, peer, **kwargs)
        finally:
            fixture["max_positions"] = original
        caps = body.get("capabilities", {})
        record = dict(profile=caps.get("profile"), accepted=reply.get("accepted"), reason=reply.get("reason"),
                      buffer_bytes=caps.get("buffer_bytes"), image_capacity=caps.get("capacity"),
                      preparing=self.contributor_roster().snapshot()["preparing"], workers=len(self.contributors))
        tmp = work / "rejection.tmp"
        tmp.write_text(json.dumps(record))
        tmp.replace(work / "rejection")
        return reply
    return original_join(self, body, peer, **kwargs)


def token(self, meta, value, forward):
    with self.lock:
        active = self.current(meta)
        before = len(active["tokens"]) if active else 0
        original_token(self, meta, value, forward)
        if active and len(active["tokens"]) > before:
            with (work / "accepted").open("a") as log:
                print(json.dumps([meta["generation"], value]), file=log)


def post(handler, session, path, query, data):
    kind = query.get("kind", [""])[0]
    if path.startswith("/api/send/") and kind in {"token", "tokens"}:
        meta = json.loads(query["meta"][0])
        item = dict(meta, **meta["items"][0]) if kind == "tokens" else meta
        generation = item["generation"]
        if (work / "capture").exists() and not (work / "packet").exists():
            tmp = work / "packet.tmp"
            tmp.write_text(json.dumps([path, kind, meta]))
            tmp.replace(work / "packet")
        if (work / "hold").exists() and generation != json.loads((work / "old-generation").read_text()):
            if not (work / "held").exists():
                marker = work / "held.tmp"
                marker.write_text(json.dumps([item.get("conv", 0), generation, item["epoch"]]))
                marker.replace(work / "held")
            deadline = time.monotonic() + 30
            while not (work / "release").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Recovery report was not released")
                time.sleep(.01)
    return original_post(handler, session, path, query, data)


qwen_protocol.SessionProtocol.join = join
Conversations.token = token
qwen_protocol.session_post = post
raise SystemExit(main())
