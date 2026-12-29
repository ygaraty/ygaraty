"""Qwen4 worker slot coordination, decode batching, and manifest identity hashing."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
from concurrent.futures import Future


def model_identity(manifest):
    """Hash the actual local weights, not just filenames or tensor shapes."""
    hashes = []
    for name in manifest["paths"]:
        with open(name, "rb") as source:
            hashes.append(hashlib.file_digest(source, "sha256").hexdigest())
    return manifest_identity(manifest, hashes)


def manifest_identity(manifest, hashes):
    metadata = {k: v for k, v in manifest.items() if k != "paths"}
    metadata["shards"] = hashes
    return hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()


class Slot:
    def __init__(self, first, last):
        self.first, self.last = first, last
        self.worker = None
        self.ready = False
        self.condition = threading.Condition()
        self.pending = None
        self.inflight = None
        self.reply = None
        self.failed = False
        self.sequence = 0
        self.polling = False
        self.gpu_peak_bytes = 0
        self.activation_batch = False
        self.activation_batch_max = 4
        self.prefix_fork = False
        self.prefill_batch = 1
        self.prefill_hidden = False
        self.mtp_verify = False
        self.mtp_head = False
        self.capabilities = None
        self.seen = 0.0

    def call(self, operation, body=b"", position=0, timeout=120):
        with self.condition:
            if not self.worker or not self.ready or self.failed:
                raise RuntimeError("Contributor is not ready")
            if self.pending or self.inflight:
                raise RuntimeError("Contributor already has work")
            self.sequence += 1
            self.reply = None
            self.pending = (self.sequence, operation, position, body)
            self.condition.notify_all()
            if not self.condition.wait_for(
                lambda: self.reply is not None or self.failed, timeout
            ):
                self.failed = True
                self.condition.notify_all()
                raise TimeoutError(
                    "Contributor timed out; restart the session"
                )
            if self.failed:
                raise RuntimeError("Contributor failed; restart the session")
            return self.reply

    def exchange(self, task_id, body, elapsed, digest):
        with self.condition:
            if self.polling:
                raise ValueError("Duplicate worker poll")
            if self.failed:
                raise ValueError("Worker is retired")
            if task_id:
                if self.inflight is None or task_id != self.inflight[0]:
                    raise ValueError("Stale or duplicate result")
                operation = self.inflight[1]
                self.reply = (body, elapsed, digest, operation)
                self.inflight = None
                self.condition.notify_all()
            elif self.inflight:
                raise ValueError("Missing result")
            self.polling = True
            self.seen = time.monotonic()
            try:
                self.condition.wait_for(
                    lambda: self.pending is not None or self.failed, 15
                )
                if self.failed:
                    raise ValueError("Worker is retired")
                task = self.pending
                self.pending = None
                self.inflight = task
                return task
            finally:
                self.polling = False
                self.seen = time.monotonic()


class ChatSlot:
    """Serialize a worker's queue and combine ready decode rows across chats."""

    def __init__(self, slot, final, width):
        self.slot, self.final, self.width = slot, final, width
        self.condition = threading.Condition()
        self.pending = []
        self.busy = False

    def call(self, chat, operation, body=b"", position=0, decode=False):
        result = Future()
        ticket = (chat, operation, body, position, decode, result)
        max_batch = max(1, min(4, int(os.environ.get("YGARATY_DECODE_BATCH_MAX", "2"))))
        with self.condition:
            self.pending.append(ticket)
            self.condition.notify_all()
            self.condition.wait_for(
                lambda: result.done() or (not self.busy and self.pending[0] is ticket)
            )
            if result.done():
                return result.result()
            self.busy = True
            if decode:
                self.condition.wait_for(lambda: len(self.pending) >= max_batch, timeout=0.004)
            group = [ticket]
            if decode:
                for t in self.pending[1:]:
                    if len(group) >= max_batch:
                        break
                    if t[4] and t[1] == operation:
                        group.append(t)
            self.pending = [t for t in self.pending if t not in group]
        try:
            if len(group) == 1:
                reply = self.slot.call("chat-" + operation, body, position * 4 + chat)
                result.set_result((*reply, 1))
            else:
                packet = b"".join(struct.pack("<II", t[0], t[3]) + t[2] for t in group)
                raw, seconds, _, _ = self.slot.call("decode-batch", packet, len(group))
                stride = 4 if self.final else self.width
                if len(raw) != len(group) * stride:
                    self.slot.failed = True
                    raise ValueError("Invalid decode batch response size")
                for i, t in enumerate(group):
                    t[5].set_result((raw[i * stride : (i + 1) * stride], seconds, "", operation, len(group)))
        except Exception as error:
            for t in group:
                if not t[5].done():
                    t[5].set_exception(error)
        finally:
            with self.condition:
                self.busy = False
                self.condition.notify_all()
        return result.result()
