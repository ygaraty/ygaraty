"""Deno-free native Qwen4 contributor host using Python ctypes + HTTP keep-alive.

Drives ``libqwen4_metal_stage.dylib`` (Apple Silicon Metal) and
``libqwen4_vulkan_stage.so`` (Linux Vulkan) directly without Deno or Node,
using ``ygaraty.backends.webgpu.checkpoints.qwen4_ple`` for host-side PLE
n-gram lookups and persistent HTTP/HTTPS connections to the coordinator.
"""

from __future__ import annotations

import ctypes
import hashlib
import http.client
import json
import signal
import ssl
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from ..webgpu.checkpoints.qwen4_ple import DiskRows, NgramConfig, NgramHistory


class PleLookup:
    """Host-side PLE n-gram lookup with snapshot/restore for speculative verify."""

    def __init__(self, manifest: dict[str, Any], *, cache_bytes: int = 16 << 20):
        ng = manifest["ngram"]
        self.config = NgramConfig(
            multipliers=tuple(int(v) for v in ng["multipliers"]),
            offsets=tuple(int(v) for v in ng["offsets"]),
            sizes=tuple(int(v) for v in ng["sizes"]),
            heads_per_ngram=int(ng["heads_per_ngram"]),
            eos=int(ng["eos"]),
        )
        t = manifest["tensors"]["per_layer_token_embd.weight"]
        tensor = SimpleNamespace(
            name="per_layer_token_embd.weight",
            kind=t["kind"],
            shape=tuple(t["shape"]),
            offset=int(t["offset"]),
            nbytes=int(t["nbytes"]),
            row_bytes=int(t["row_bytes"]),
        )
        self.disk = DiskRows(manifest["paths"][int(t["shard"])], tensor, cache_bytes=cache_bytes)
        self.history = NgramHistory(self.config)
        self.position = 0

    def lookup(self, token: int, position: int) -> np.ndarray:
        if position != self.position:
            raise ValueError(
                f"PLE position mismatch ({position} != {self.position}); reset before reuse"
            )
        rows = self.history.rows([int(token)])[0]
        vals = self.disk.read(rows).reshape(-1)
        self.position += 1
        return vals

    def snapshot(self) -> tuple[list[int], int]:
        return (list(self.history.previous), self.position)

    def restore(self, snap: tuple[list[int], int]) -> None:
        self.history.previous = list(snap[0])
        self.position = int(snap[1])

    def reset(self) -> None:
        self.history.reset()
        self.position = 0

    def close(self) -> None:
        self.disk.close()


class NativeStageFFI:
    """ctypes binding to libqwen4_metal_stage.dylib or libqwen4_vulkan_stage.so."""

    def __init__(
        self,
        lib_path: str | Path,
        shader_dir: str | Path,
        manifest_path: str | Path,
        first: int,
        last: int,
        context: int,
        *,
        backend: str = "metal",
        mtp_manifest_path: str | Path | None = None,
        dflash_dir: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.manifest["config"]["context"] = int(context)
        self.first = int(first)
        self.last = int(last)
        self.total_layers = int(self.manifest["config"]["layers"])
        self.width = int(self.manifest["config"]["hidden"]) * int(self.manifest["config"]["hc"])
        self.has_ple = any(
            self.first <= int(layer) < self.last
            for layer in self.manifest["config"].get("ple_layers", ())
        )
        self.ple = PleLookup(self.manifest) if self.has_ple else None

        self.position = 0
        self.mtp_position = 0
        self.last_verify_count = 0
        self.has_mtp = False
        self.has_dflash = False

        self.tok_in = np.zeros(8, dtype=np.uint32)
        self.tok_out = np.zeros(8, dtype=np.uint32)
        self.ple_buf = np.zeros(8 * 2048, dtype=np.float32)
        self.hid_in = np.zeros(8 * self.width, dtype=np.float32)
        self.hid_out = np.zeros(8 * self.width, dtype=np.float32)
        self.draft_out = np.zeros(8, dtype=np.uint32)

        self._lib = ctypes.CDLL(str(lib_path))
        prefix = "qwen4_vulkan_stage_" if backend == "vulkan" else "qwen4_metal_stage_"
        self._bind_core(prefix)

        self._handle = self._fn_create(
            str(shader_dir).encode("utf-8"),
            str(manifest_path).encode("utf-8"),
            ctypes.c_uint32(self.first),
            ctypes.c_uint32(self.last),
            ctypes.c_uint32(context),
            ctypes.c_uint32(8),
        )
        if not self._handle:
            raise RuntimeError(f"{prefix}create failed")

        if backend == "metal":
            self._bind_metal_speculative()
            if dflash_dir and self.last == self.total_layers:
                rc = self._fn_dflash_load(self._handle, str(dflash_dir).encode("utf-8"))
                if rc != 0:
                    raise RuntimeError(f"qwen4_metal_dflash_load failed ({rc})")
                self.has_dflash = True
            elif mtp_manifest_path and self.last == self.total_layers:
                rc = self._fn_mtp_load(self._handle, str(mtp_manifest_path).encode("utf-8"))
                if rc != 0:
                    raise RuntimeError(f"qwen4_metal_mtp_load failed ({rc})")
                self.has_mtp = True

    def allocated_bytes(self) -> int:
        return self._allocated(self._handle) if self._allocated is not None else 0

    def _bind_core(self, prefix: str) -> None:
        self._allocated = getattr(self._lib, prefix + "allocated_bytes", None)
        if self._allocated is not None:
            self._allocated.argtypes = [ctypes.c_void_p]
            self._allocated.restype = ctypes.c_uint64
        self._fn_create = getattr(self._lib, prefix + "create")
        self._fn_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self._fn_create.restype = ctypes.c_void_p

        self._fn_forward = getattr(self._lib, prefix + "forward")
        self._fn_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
        self._fn_forward.restype = ctypes.c_int32

        self._fn_commit_verify = getattr(self._lib, prefix + "commit_verify")
        self._fn_commit_verify.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._fn_commit_verify.restype = ctypes.c_int32

        self._fn_reset = getattr(self._lib, prefix + "reset")
        self._fn_reset.argtypes = [ctypes.c_void_p]
        self._fn_reset.restype = None

        self._fn_destroy = getattr(self._lib, prefix + "destroy")
        self._fn_destroy.argtypes = [ctypes.c_void_p]
        self._fn_destroy.restype = None

        self._fn_set_sampling = getattr(self._lib, prefix + "set_sampling")
        self._fn_set_sampling.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint64,
        ]
        self._fn_set_sampling.restype = None

    def _bind_metal_speculative(self) -> None:
        self._fn_mtp_load = self._lib.qwen4_metal_mtp_load
        self._fn_mtp_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._fn_mtp_load.restype = ctypes.c_int32

        self._fn_mtp_step = self._lib.qwen4_metal_mtp_step
        self._fn_mtp_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self._fn_mtp_step.restype = ctypes.c_int32

        self._fn_dflash_load = self._lib.qwen4_metal_dflash_load
        self._fn_dflash_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._fn_dflash_load.restype = ctypes.c_int32

        self._fn_dflash_commit = self._lib.qwen4_metal_dflash_commit_context
        self._fn_dflash_commit.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        self._fn_dflash_commit.restype = ctypes.c_int32

        self._fn_dflash_draft = self._lib.qwen4_metal_dflash_draft
        self._fn_dflash_draft.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        self._fn_dflash_draft.restype = ctypes.c_int32

    def _fill_ple(self, tokens: np.ndarray, start_pos: int) -> int:
        if self.ple is None:
            return 0
        for j, tok in enumerate(tokens):
            row = self.ple.lookup(int(tok), start_pos + j)
            self.ple_buf[j * 2048 : (j + 1) * 2048] = row
        return int(self.ple_buf.ctypes.data)

    def _forward_chunk(
        self,
        count: int,
        ple_ptr: int,
        hid_in_ptr: int,
        want_tokens: bool,
        want_hidden: bool,
        capture_snaps: bool,
    ) -> None:
        rc = self._fn_forward(
            self._handle,
            int(self.tok_in.ctypes.data),
            ple_ptr or None,
            ctypes.c_uint32(count),
            hid_in_ptr or None,
            int(self.tok_out.ctypes.data) if want_tokens else None,
            int(self.hid_out.ctypes.data) if want_hidden else None,
            ctypes.c_int32(1 if capture_snaps else 0),
        )
        if rc != 0:
            raise RuntimeError(f"qwen4_{self.backend}_stage_forward failed ({rc})")
        self.position += count
        if capture_snaps:
            self.last_verify_count = count

    def run_token(self, token: int, hidden: np.ndarray | None = None) -> int:
        self.tok_in[0] = token
        ple_ptr = self._fill_ple(self.tok_in[:1], self.position)
        hid_ptr = 0
        if self.first > 0 and hidden is not None:
            self.hid_in[: self.width] = hidden
            hid_ptr = int(self.hid_in.ctypes.data)
        self._forward_chunk(1, ple_ptr, hid_ptr, True, False, False)
        return int(self.tok_out[0])

    def run_hidden(self, token: int, hidden: np.ndarray | None = None) -> bytes:
        self.tok_in[0] = token
        ple_ptr = self._fill_ple(self.tok_in[:1], self.position)
        hid_ptr = 0
        if self.first > 0 and hidden is not None:
            self.hid_in[: self.width] = hidden
            hid_ptr = int(self.hid_in.ctypes.data)
        self._forward_chunk(1, ple_ptr, hid_ptr, False, True, False)
        return self.hid_out[: self.width].tobytes()

    def advance(self, token: int, hidden: np.ndarray | None = None) -> None:
        self.tok_in[0] = token
        ple_ptr = self._fill_ple(self.tok_in[:1], self.position)
        hid_ptr = 0
        if self.first > 0 and hidden is not None:
            self.hid_in[: self.width] = hidden
            hid_ptr = int(self.hid_in.ctypes.data)
        self._forward_chunk(1, ple_ptr, hid_ptr, False, False, False)

    def prefill(self, tokens: np.ndarray) -> bytes:
        is_final = self.last == self.total_layers
        chunks: list[bytes] = []
        for i in range(0, len(tokens), 8):
            sl = tokens[i : i + 8]
            c = len(sl)
            start_pos = self.position
            self.tok_in[:c] = sl
            ple_ptr = self._fill_ple(sl, start_pos)
            self._forward_chunk(c, ple_ptr, 0, False, not is_final, False)
            if self.has_dflash:
                self.dflash_commit_context(c, start_pos)
            if not is_final:
                chunks.append(self.hid_out[: c * self.width].tobytes())
        return b"".join(chunks)

    def prefill_hidden(self, tokens: np.ndarray, embeddings: np.ndarray) -> bytes:
        is_final = self.last == self.total_layers
        chunks: list[bytes] = []
        hidden_dim = self.width // 4
        for i in range(0, len(tokens), 8):
            sl = tokens[i : i + 8]
            c = len(sl)
            start_pos = self.position
            self.tok_in[:c] = sl
            emb_chunk = embeddings[i : i + c].reshape(c, 1, hidden_dim)
            broadcast = np.broadcast_to(emb_chunk, (c, 4, hidden_dim)).reshape(-1)
            self.hid_in[: c * self.width] = broadcast
            ple_ptr = self._fill_ple(sl, start_pos)
            self._forward_chunk(c, ple_ptr, int(self.hid_in.ctypes.data), False, not is_final, False)
            if self.has_dflash:
                self.dflash_commit_context(c, start_pos)
            if not is_final:
                chunks.append(self.hid_out[: c * self.width].tobytes())
        return b"".join(chunks)

    def prefill_residuals(self, tokens: np.ndarray, inputs: np.ndarray) -> None:
        for i in range(0, len(tokens), 8):
            sl = tokens[i : i + 8]
            c = len(sl)
            start_pos = self.position
            self.tok_in[:c] = sl
            self.hid_in[: c * self.width] = inputs[i : i + c].reshape(-1)
            ple_ptr = self._fill_ple(sl, start_pos)
            self._forward_chunk(c, ple_ptr, int(self.hid_in.ctypes.data), False, False, False)
            if self.has_dflash:
                self.dflash_commit_context(c, start_pos)

    def verify(self, tokens: np.ndarray, inputs: np.ndarray | None = None) -> np.ndarray:
        count = len(tokens)
        if not 1 <= count <= 8:
            raise ValueError(f"Unsupported verify batch {count}")
        self.tok_in[:count] = tokens
        ple_ptr = self._fill_ple(tokens, self.position)
        hid_ptr = 0
        if self.first > 0 and inputs is not None:
            self.hid_in[: count * self.width] = inputs.reshape(-1)
            hid_ptr = int(self.hid_in.ctypes.data)
        is_final = self.last == self.total_layers
        self._forward_chunk(count, ple_ptr, hid_ptr, is_final, not is_final, True)
        if is_final:
            return self.tok_out[:count].copy()
        return self.hid_out[: count * self.width].copy()

    def commit_verify(self, accepted: int) -> None:
        rc = self._fn_commit_verify(self._handle, ctypes.c_uint32(accepted))
        if rc != 0:
            raise RuntimeError(f"qwen4_{self.backend}_stage_commit_verify failed ({rc})")
        self.position -= self.last_verify_count - accepted

    def mtp_step(self, token: int, h_slot: int, select: bool) -> int:
        rc = self._fn_mtp_step(
            self._handle,
            ctypes.c_uint32(token),
            None,
            ctypes.c_uint32(h_slot & 0xFFFFFFFF),
            ctypes.c_uint32(self.mtp_position),
            ctypes.c_int32(1 if select else 0),
            int(self.draft_out.ctypes.data) if select else None,
        )
        if rc != 0:
            raise RuntimeError(f"qwen4_metal_mtp_step failed ({rc})")
        self.mtp_position += 1
        return int(self.draft_out[0]) if select else -1

    def dflash_commit_context(self, count: int, pos0: int) -> None:
        if not self.has_dflash:
            return
        rc = self._fn_dflash_commit(self._handle, ctypes.c_uint32(count), ctypes.c_uint32(pos0))
        if rc != 0:
            raise RuntimeError(f"qwen4_metal_dflash_commit_context failed ({rc})")

    def dflash_draft(self, verified_token: int, pos: int, k: int) -> np.ndarray:
        rc = self._fn_dflash_draft(
            self._handle,
            ctypes.c_uint32(verified_token),
            ctypes.c_uint32(pos),
            ctypes.c_uint32(k),
            int(self.draft_out.ctypes.data),
        )
        if rc != 0:
            raise RuntimeError(f"qwen4_metal_dflash_draft failed ({rc})")
        return self.draft_out[:k].copy()

    def set_sampling(self, temperature: float, top_p: float, top_k: int, seed: int) -> None:
        self._fn_set_sampling(
            self._handle,
            ctypes.c_float(temperature),
            ctypes.c_float(top_p),
            ctypes.c_uint32(top_k),
            ctypes.c_uint64(seed),
        )

    def reset(self) -> None:
        self._fn_reset(self._handle)
        if self.ple is not None:
            self.ple.reset()
        self.position = 0
        self.mtp_position = 0

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._fn_destroy(self._handle)
            self._handle = None
        if self.ple is not None:
            self.ple.close()
            self.ple = None


class _CoordinatorClient:
    """Persistent keep-alive HTTP/HTTPS client to the Qwen4 coordinator."""

    def __init__(self, base_url: str, key: str, ca_file: str | Path | None = None):
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid coordinator origin: {base_url}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.key = key
        self.worker = ""
        self._ssl_ctx: ssl.SSLContext | None = None
        if self.scheme == "https":
            self._ssl_ctx = ssl.create_default_context(
                cafile=str(ca_file) if ca_file else None
            )
        self._conn: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self.host, self.port, timeout=150, context=self._ssl_ctx
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self.host, self.port, timeout=150
                )
        return self._conn

    def post(
        self, path: str, body: bytes = b"", headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        hdrs = {
            "Authorization": f"Bearer {self.key}",
            "X-Worker": self.worker,
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }
        if headers:
            hdrs.update(headers)
        for attempt in range(2):
            conn = self._connect()
            try:
                conn.request("POST", path, body=body, headers=hdrs)
                resp = conn.getresponse()
                data = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                if resp.status >= 400:
                    raise RuntimeError(f"Coordinator returned HTTP {resp.status}")
                return resp.status, resp_headers, data
            except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("Unreachable")

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


def handle_operation(
    stage: Any,
    operation: str,
    raw: bytes,
    state: dict[str, Any],
) -> tuple[bytes, str]:
    """Execute one coordinator exchange operation on a NativeStageFFI (or mock) stage."""
    digest = ""
    width = stage.width

    if operation == "reset":
        stage.reset()
        state["ple_before_verify"] = None
        state["verify_head_tokens"] = None
        return b"", ""

    if operation == "sampling":
        temperature, top_p, top_k, seed = struct.unpack("<ffIQ", raw[:20])
        stage.set_sampling(temperature, top_p, top_k, seed)
        return b"", ""

    if operation == "commit-verify":
        (accepted,) = struct.unpack("<I", raw[:4])
        stage.commit_verify(accepted)
        ple_snap = state.get("ple_before_verify")
        head_toks = state.get("verify_head_tokens")
        if ple_snap is not None and head_toks is not None and stage.ple is not None and accepted < len(head_toks):
            stage.ple.restore(ple_snap)
            start = state["verify_head_start"]
            for j in range(accepted):
                stage.ple.lookup(int(head_toks[j]), start + j)
        state["ple_before_verify"] = None
        state["verify_head_tokens"] = None
        return b"", ""

    if operation == "step-token-mtp":
        k, token = struct.unpack("<II", raw[:8])
        hidden = None if stage.first == 0 else np.frombuffer(raw, dtype=np.float32, offset=8)
        start_pos = stage.position
        next_tok = stage.run_token(token, hidden)
        if stage.has_dflash:
            stage.dflash_commit_context(1, start_pos)
        out = [next_tok] + [0] * k
        if k > 0:
            if stage.has_dflash:
                drafted = stage.dflash_draft(next_tok, start_pos + 1, k)
                for idx in range(k):
                    out[1 + idx] = int(drafted[idx])
            elif stage.has_mtp:
                d_tok = stage.mtp_step(next_tok, 0, True)
                out[1] = d_tok
                for idx in range(1, k):
                    d_tok = stage.mtp_step(d_tok, 0xFFFFFFFF, True)
                    out[1 + idx] = d_tok
        return struct.pack(f"<{1 + k}I", *out), ""

    if operation == "verify":
        single_worker = stage.first == 0 and stage.last == stage.total_layers
        if single_worker:
            k, m = struct.unpack("<II", raw[:8])
            tokens = np.frombuffer(raw, dtype=np.uint32, count=m, offset=8)
            ple_snap = stage.ple.snapshot() if stage.ple is not None else None
            start_pos = stage.position
            preds = stage.verify(tokens)
            accepted = 1
            for idx in range(m - 1):
                if int(preds[idx]) == int(tokens[idx + 1]):
                    accepted += 1
                else:
                    break
            stage.commit_verify(accepted)
            if ple_snap is not None and stage.ple is not None and accepted < m:
                stage.ple.restore(ple_snap)
                for j in range(accepted):
                    stage.ple.lookup(int(tokens[j]), start_pos + j)
            if stage.has_dflash:
                stage.dflash_commit_context(accepted, start_pos)
            elif stage.has_mtp:
                rejected_extra = max(0, (m - 2) - max(0, accepted - 2))
                stage.mtp_position = max(0, stage.mtp_position - rejected_extra)
            out = [accepted] + [int(preds[j]) for j in range(accepted)] + [0] * k
            if k > 0:
                if stage.has_dflash:
                    drafted = stage.dflash_draft(int(preds[accepted - 1]), start_pos + accepted, k)
                    for idx in range(k):
                        out[1 + accepted + idx] = int(drafted[idx])
                elif stage.has_mtp:
                    for j in range(accepted - 1):
                        stage.mtp_step(int(preds[j]), j, False)
                    d_tok = stage.mtp_step(int(preds[accepted - 1]), accepted - 1, True)
                    out[1 + accepted] = d_tok
                    for idx in range(1, k):
                        d_tok = stage.mtp_step(d_tok, 0xFFFFFFFF, True)
                        out[1 + accepted + idx] = d_tok
            return struct.pack(f"<{len(out)}I", *out), ""

        if stage.first == 0:
            prev_commit, m = struct.unpack("<II", raw[:8])
            if prev_commit > 0:
                stage.commit_verify(prev_commit)
                ple_snap = state.get("ple_before_verify")
                head_toks = state.get("verify_head_tokens")
                if ple_snap is not None and head_toks is not None and stage.ple is not None and prev_commit < len(head_toks):
                    stage.ple.restore(ple_snap)
                    start = state["verify_head_start"]
                    for j in range(prev_commit):
                        stage.ple.lookup(int(head_toks[j]), start + j)
                state["ple_before_verify"] = None
                state["verify_head_tokens"] = None
            tokens = np.frombuffer(raw, dtype=np.uint32, count=m, offset=8).copy()
            state["ple_before_verify"] = stage.ple.snapshot() if stage.ple is not None else None
            state["verify_head_tokens"] = tokens
            state["verify_head_start"] = stage.position
            res = stage.verify(tokens)
            return res.tobytes(), ""

        k, m = struct.unpack("<II", raw[:8])
        tokens = np.frombuffer(raw, dtype=np.uint32, count=m, offset=8)
        float_base = (2 + m) * 4
        inputs = np.frombuffer(raw, dtype=np.float32, count=m * width, offset=float_base).reshape(m, width)
        start_pos = stage.position
        preds = stage.verify(tokens, inputs)
        accepted = 1
        for idx in range(m - 1):
            if int(preds[idx]) == int(tokens[idx + 1]):
                accepted += 1
            else:
                break
        stage.commit_verify(accepted)
        if stage.has_dflash:
            stage.dflash_commit_context(accepted, start_pos)
        elif stage.has_mtp:
            rejected_extra = max(0, (m - 2) - max(0, accepted - 2))
            stage.mtp_position = max(0, stage.mtp_position - rejected_extra)
        out = [accepted] + [int(preds[j]) for j in range(accepted)] + [0] * k
        if k > 0:
            if stage.has_dflash:
                drafted = stage.dflash_draft(int(preds[accepted - 1]), start_pos + accepted, k)
                for idx in range(k):
                    out[1 + accepted + idx] = int(drafted[idx])
            elif stage.has_mtp:
                for j in range(accepted - 1):
                    stage.mtp_step(int(preds[j]), j, False)
                d_tok = stage.mtp_step(int(preds[accepted - 1]), accepted - 1, True)
                out[1 + accepted] = d_tok
                for idx in range(1, k):
                    d_tok = stage.mtp_step(d_tok, 0xFFFFFFFF, True)
                    out[1 + accepted + idx] = d_tok
        return struct.pack(f"<{len(out)}I", *out), ""

    if operation == "prefill-hidden":
        hidden_dim = width // 4
        row_bytes = 4 + hidden_dim * 4
        count = len(raw) // row_bytes
        tokens = np.frombuffer(raw, dtype=np.uint32, count=count, offset=0)
        embeddings = np.frombuffer(raw, dtype=np.float32, count=count * hidden_dim, offset=count * 4).reshape(count, hidden_dim)
        return stage.prefill_hidden(tokens, embeddings), ""

    if operation == "prefill-activations":
        count = len(raw) // (4 + width * 4)
        tokens = np.frombuffer(raw, dtype=np.uint32, count=count, offset=0)
        inputs = np.frombuffer(raw, dtype=np.float32, count=count * width, offset=count * 4).reshape(count, width)
        stage.prefill_residuals(tokens, inputs)
        return b"", ""

    if operation == "prefill-batch":
        tokens = np.frombuffer(raw, dtype=np.uint32)
        return stage.prefill(tokens), ""

    if operation == "prefill":
        (token,) = struct.unpack("<I", raw[:4])
        hidden = None if stage.first == 0 else np.frombuffer(raw, dtype=np.float32, offset=4)
        start_pos = stage.position
        stage.advance(token, hidden)
        if stage.has_dflash:
            stage.dflash_commit_context(1, start_pos)
        return b"", ""

    if operation in ("step-token", "step"):
        (token,) = struct.unpack("<I", raw[:4])
        hidden = None if stage.first == 0 else np.frombuffer(raw, dtype=np.float32, offset=4)
        start_pos = stage.position
        if stage.last == stage.total_layers:
            tok = stage.run_token(token, hidden)
            body = struct.pack("<I", tok)
            if stage.has_dflash:
                stage.dflash_commit_context(1, start_pos)
            if operation == "step":
                digest = hashlib.sha256(body).hexdigest()
            return body, digest
        return stage.run_hidden(token, hidden), ""

    raise ValueError(f"Unknown work operation: {operation}")


def run_native_contributor(
    *,
    url: str,
    key: str,
    identity: str,
    slot: int,
    manifest_path: str | Path,
    lib_path: str | Path,
    shader_dir: str | Path,
    backend: str,
    capabilities: dict[str, Any] | None = None,
    mtp_manifest_path: str | Path | None = None,
    dflash_dir: str | Path | None = None,
    ca_file: str | Path | None = None,
) -> int:
    """Run the Deno-free native Metal/Vulkan contributor loop until stopped."""
    stopped = False

    def _stop(*_args):
        nonlocal stopped
        stopped = True

    prev_int = signal.signal(signal.SIGINT, _stop)
    prev_term = signal.signal(signal.SIGTERM, _stop)

    client = _CoordinatorClient(url, key, ca_file=ca_file)
    stage: NativeStageFFI | None = None
    try:
        join_payload = {
            "identity": identity,
            "executor": "c-wgpu",
            "slot": int(slot),
            "capabilities": capabilities,
            "decodeBatch": 1,
            "prefixFork": False,
            "activationBatch": True,
            "activationBatchMax": 8,
            "mtpVerify": True,
            "mtpHead": bool(mtp_manifest_path or dflash_dir),
            "prefillBatch": 8,
            "prefillHidden": True,
        }
        _, _, join_raw = client.post("/qwen4/join", json.dumps(join_payload).encode("utf-8"))
        joined = json.loads(join_raw)
        worker = joined.get("worker", "")
        if not isinstance(worker, str) or len(worker) != 48 or joined.get("identity") != identity:
            raise ValueError("Invalid coordinator join assignment")
        client.worker = worker

        stage = NativeStageFFI(
            lib_path,
            shader_dir,
            manifest_path,
            int(joined["first"]),
            int(joined["last"]),
            int(joined["context"]),
            backend=backend,
            mtp_manifest_path=mtp_manifest_path if backend == "metal" else None,
            dflash_dir=dflash_dir if backend == "metal" else None,
        )
        client.post("/qwen4/ready", b"")
        print(
            json.dumps(
                {
                    "ready": True,
                    "host": "python-native",
                    "executor": f"{backend}-native",
                    "routedExperts": f"{backend}-resident",
                    "mtpHead": stage.has_mtp or stage.has_dflash,
                    "drafter": (
                        "metal-dflash2"
                        if stage.has_dflash
                        else ("metal-mtp" if stage.has_mtp else "none")
                    ),
                    "slot": int(slot),
                    "layers": [stage.first, stage.last],
                }
            ),
            flush=True,
        )

        body = b""
        task = 0
        seconds = 0.0
        digest = ""
        state: dict[str, Any] = {}
        while not stopped:
            status, hdrs, raw = client.post(
                "/qwen4/exchange",
                body,
                {
                    "X-Task": str(task),
                    "X-Seconds": f"{seconds:.6f}",
                    "X-GPU-Peak-Bytes": str(stage.allocated_bytes()),
                    "X-Logits-SHA256": digest,
                },
            )
            body = b""
            task = 0
            seconds = 0.0
            digest = ""
            if status == 204:
                continue
            next_task = int(hdrs.get("x-task", "0"))
            operation = hdrs.get("x-operation", "")
            if operation.startswith("chat-"):
                operation = operation[5:]
            if next_task < 1:
                raise ValueError("Invalid task identity")
            t0 = time.perf_counter()
            body, digest = handle_operation(stage, operation, raw, state)
            seconds = time.perf_counter() - t0
            task = next_task
        return 0
    finally:
        if client.worker:
            try:
                client.post("/qwen4/leave", b"")
            except Exception:
                pass
        client.close()
        if stage is not None:
            stage.close()
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
