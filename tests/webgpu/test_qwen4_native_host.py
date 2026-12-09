"""Tests for the Deno-free Python native Qwen4 contributor host."""

from __future__ import annotations

import struct

import numpy as np

from ygaraty.backends.native.qwen4_native_host import handle_operation


class _MockPle:
    def __init__(self):
        self.pos = 0
        self.history: list[int] = []

    def lookup(self, token: int, position: int):
        assert position == self.pos
        self.history.append(token)
        self.pos += 1
        return np.zeros(2048, dtype=np.float32)

    def snapshot(self):
        return (list(self.history), self.pos)

    def restore(self, snap):
        self.history = list(snap[0])
        self.pos = snap[1]

    def reset(self):
        self.history.clear()
        self.pos = 0


class _MockNativeStage:
    def __init__(self, first=0, last=40, total_layers=40, *, has_mtp=False, has_dflash=False):
        self.first = first
        self.last = last
        self.total_layers = total_layers
        self.width = 16
        self.position = 0
        self.mtp_position = 0
        self.has_mtp = has_mtp
        self.has_dflash = has_dflash
        self.ple = _MockPle() if first == 0 else None
        self.sampling = None
        self.commits: list[int] = []
        self.dflash_commits: list[tuple[int, int]] = []
        self.mtp_calls: list[tuple[int, int, bool]] = []

    def reset(self):
        self.position = 0
        self.mtp_position = 0
        if self.ple:
            self.ple.reset()

    def set_sampling(self, temp, top_p, top_k, seed):
        self.sampling = (round(temp, 3), round(top_p, 3), top_k, seed)

    def run_token(self, token, hidden=None):
        if self.ple:
            self.ple.lookup(token, self.position)
        self.position += 1
        return token + 10

    def run_hidden(self, token, hidden=None):
        if self.ple:
            self.ple.lookup(token, self.position)
        self.position += 1
        return np.full(self.width, float(token), dtype=np.float32).tobytes()

    def advance(self, token, hidden=None):
        if self.ple:
            self.ple.lookup(token, self.position)
        self.position += 1

    def prefill(self, tokens):
        for t in tokens:
            if self.ple:
                self.ple.lookup(int(t), self.position)
            self.position += 1
        if self.last == self.total_layers:
            return b""
        return np.zeros((len(tokens), self.width), dtype=np.float32).tobytes()

    def prefill_residuals(self, tokens, inputs):
        self.position += len(tokens)

    def verify(self, tokens, inputs=None):
        for t in tokens:
            if self.ple:
                self.ple.lookup(int(t), self.position)
            self.position += 1
        if self.last == self.total_layers:
            # Accept first draft (preds[0] == tokens[1]), reject second.
            out = np.array([int(tokens[1]) if len(tokens) > 1 else 99, 777, 888][: len(tokens)], dtype=np.uint32)
            return out
        return np.zeros((len(tokens), self.width), dtype=np.float32)

    def commit_verify(self, accepted):
        self.commits.append(accepted)

    def mtp_step(self, token, h_slot, select):
        self.mtp_calls.append((token, h_slot, select))
        self.mtp_position += 1
        return token + 100 if select else -1

    def dflash_commit_context(self, count, pos0):
        self.dflash_commits.append((count, pos0))

    def dflash_draft(self, verified_token, pos, k):
        return np.array([verified_token + 1 + i for i in range(k)], dtype=np.uint32)


def test_native_host_core_operations_and_sampling():
    stage = _MockNativeStage(first=0, last=40, total_layers=40, has_mtp=True)
    state = {}

    body, digest = handle_operation(stage, "sampling", struct.pack("<ffIQ", 0.7, 0.9, 40, 12345), state)
    assert body == b"" and digest == ""
    assert stage.sampling == (0.7, 0.9, 40, 12345)

    body, _ = handle_operation(stage, "prefill-batch", struct.pack("<3I", 1, 2, 3), state)
    assert body == b"" and stage.position == 3

    body, digest = handle_operation(stage, "step", struct.pack("<I", 5), state)
    assert struct.unpack("<I", body) == (15,)
    assert len(digest) == 64

    body, _ = handle_operation(stage, "step-token-mtp", struct.pack("<II", 2, 20), state)
    vals = struct.unpack("<3I", body)
    assert vals == (30, 130, 230)

    handle_operation(stage, "reset", b"", state)
    assert stage.position == 0 and stage.ple.pos == 0


def test_native_host_verify_single_worker_ple_rollback_and_dflash():
    stage = _MockNativeStage(first=0, last=40, total_layers=40, has_dflash=True)
    state = {}
    # M=3 tokens [10, 20, 30], K=2 drafts; mock accepts 2 (preds[0]==20, preds[1]==777!=30)
    raw = struct.pack("<II3I", 2, 3, 10, 20, 30)
    body, _ = handle_operation(stage, "verify", raw, state)
    vals = struct.unpack(f"<{len(body) // 4}I", body)
    assert vals[0] == 2  # accepted
    assert vals[1:3] == (20, 777)
    assert vals[3:5] == (778, 779)  # DFlash2 K=2 drafts
    assert stage.commits == [2]
    assert stage.dflash_commits == [(2, 0)]
    # PLE history rolled back to only the 2 accepted tokens!
    assert stage.ple.history == [10, 20]
    assert stage.ple.pos == 2


def test_native_host_two_worker_head_commit_verify():
    head = _MockNativeStage(first=0, last=16, total_layers=40)
    state = {}
    # Head worker verifies 3 tokens -> returns 3 * width floats
    raw = struct.pack("<II3I", 0, 3, 100, 101, 102)
    body, _ = handle_operation(head, "verify", raw, state)
    assert len(body) == 3 * head.width * 4
    assert head.ple.history == [100, 101, 102]

    # Coordinator commits only 1 accepted token -> head rolls back PLE to [100]
    handle_operation(head, "commit-verify", struct.pack("<I", 1), state)
    assert head.commits == [1]
    assert head.ple.history == [100]
    assert head.ple.pos == 1
