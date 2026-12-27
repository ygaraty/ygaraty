"""Distributed Native Metal + Vulkan StageImageV2 runner for Muse-Glimmer-1.5-30B-NVFP4.

Supports:
  - `worker`: loads one layer slice `[first, last)` directly from local sharded
    `.safetensors` into Metal (Apple Silicon) or Vulkan (AMD/Linux) VRAM and serves
    binary `/step` and `/reset` over persistent HTTP (`TCP_NODELAY`).
  - `generate`: streams text generation across 1..N stage workers and reports
    prefill/decode throughput and per-stage GPU timings.
  - `serve`: exposes an OpenAI-compatible `/v1/chat/completions` endpoint backed by
    1..N stage workers.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from ygaraty.compiler.kernel_registry import METAL_PACKED_DIR
from ygaraty.models.muse_glimmer_tape import (
    compile_muse_glimmer_stage,
    inspect_muse_glimmer_safetensors,
)

_YG_CMD_DISPATCH = 0
_YG_CMD_PUSH_4 = 4
_VULKAN_BUILD_LOCK = threading.Lock()
_CACHED_VULKAN_LIB: ctypes.CDLL | None = None


def load_packed_vulkan_lib() -> ctypes.CDLL:
    """Compile (cached) and load `libygaraty_packed_vulkan.so` from `vulkan_device.cpp`."""
    global _CACHED_VULKAN_LIB
    if _CACHED_VULKAN_LIB is not None:
        return _CACHED_VULKAN_LIB

    with _VULKAN_BUILD_LOCK:
        if _CACHED_VULKAN_LIB is not None:
            return _CACHED_VULKAN_LIB

        src = (
            Path(__file__).resolve().parents[1]
            / "backends"
            / "native"
            / "agent"
            / "vulkan_device.cpp"
        )
        h = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        so_path = base / "ygaraty" / "native" / f"muse-vulkan-{h}" / "libygaraty_packed_vulkan.so"
        if not so_path.is_file():
            so_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = so_path.with_suffix(".tmp.so")
            cmd = [
                "c++",
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-Wno-missing-field-initializers",
                "-pthread",
                str(src),
                "-lvulkan",
                "-ldl",
                "-o",
                str(tmp),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Failed to build libygaraty_packed_vulkan.so: {res.stderr.strip()}")
            tmp.replace(so_path)

        lib = ctypes.CDLL(str(so_path))
        lib.yg_open.argtypes = []
        lib.yg_open.restype = ctypes.c_void_p
        lib.yg_close.argtypes = [ctypes.c_void_p]
        lib.yg_close.restype = None
        lib.yg_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.yg_name.restype = None
        lib.yg_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.yg_buffer.restype = ctypes.c_uint32
        lib.yg_release_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.yg_release_buffer.restype = None
        lib.yg_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.yg_write.restype = ctypes.c_int
        lib.yg_wait.argtypes = [ctypes.c_void_p]
        lib.yg_wait.restype = ctypes.c_int
        lib.yg_map.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.yg_map.restype = ctypes.c_int
        lib.yg_spirv.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.yg_spirv.restype = ctypes.c_uint32
        lib.yg_bind.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.yg_bind.restype = ctypes.c_uint32
        lib.yg_execute.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.yg_execute.restype = ctypes.c_int

        _CACHED_VULKAN_LIB = lib
        return lib


def _sample_logits(logits: np.ndarray, *, temperature: float = 0.0, top_p: float = 0.95) -> int:
    if temperature <= 0.0:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / float(temperature)
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        csum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(csum, top_p)) + 1
        keep = order[: max(1, cutoff)]
        p_keep = probs[keep]
        p_keep /= np.sum(p_keep)
        return int(np.random.choice(keep, p=p_keep))
    return int(np.random.choice(len(probs), p=probs))


class MuseGlimmerStageEngine:
    """Executes one `[first, last)` stage of Muse-Glimmer-1.5-NVFP4 on Metal or Vulkan."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        first: int,
        last: int,
        backend: str = "metal",
        context: int = 8192,
        use_tensor_gemm: bool = False,
        dflash_tap_layers: tuple[int, ...] = (),
        verify_batches: tuple[int, ...] = (),
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.backend = backend
        self.first = int(first)
        self.last = int(last)
        self.context = int(context)
        self._lock = threading.Lock()

        t0 = time.perf_counter()
        self.manifest = inspect_muse_glimmer_safetensors(self.model_dir, context=self.context)
        self.cfg = self.manifest["config"]
        self.num_layers = int(self.cfg["layers"])
        self.hidden = int(self.cfg["hidden"])
        self.vocab = int(self.cfg["vocab"])

        print(
            f"[muse-worker] Compiling stage [{self.first}, {self.last})/{self.num_layers} "
            f"for {self.backend} (ctx={self.context})...",
            flush=True,
        )
        self.image = compile_muse_glimmer_stage(
            self.manifest,
            self.first,
            self.last,
            target=self.backend,
            context=self.context,
            batch_sizes=(4, 8, 16, 32),
            compile_spirv=(self.backend == "vulkan"),
            use_tensor_gemm=use_tensor_gemm,
            dflash_tap_layers=dflash_tap_layers,
            verify_batches=verify_batches,
        )
        if self.backend == "vulkan":
            self.lib = load_packed_vulkan_lib()
        else:
            from ygaraty.multimodal.metal_vision import load_packed_metal_lib
            self.lib = load_packed_metal_lib()

        self.gpu = self.lib.yg_open()
        if not self.gpu:
            raise RuntimeError(f"Failed to open {self.backend} GPU")

        name_buf = ctypes.create_string_buffer(256)
        self.lib.yg_name(self.gpu, name_buf)
        self.adapter = name_buf.value.decode("utf-8", errors="replace")

        self.buffers: list[int] = []
        self.pipelines: list[int] = []
        self.bindings: list[int] = []

        self._load_buffers()
        self._compile_pipelines()
        if self.backend == "metal" and hasattr(self.lib, "metal_flush_archive"):
            self.lib.metal_flush_archive(self.gpu)
        self._create_bindings()
        self._decode_prog = self._precompile_program(self.image["programs"][0][0]["commands"])
        self._prefill_progs: dict[int, tuple[np.ndarray, list[tuple[int, int]]]] = {
            1: self._precompile_program(self.image["prefillSingle"][0]["commands"])
        }
        for t_str, prog_idx in (self.image.get("prefillBatches") or {}).items():
            self._prefill_progs[int(t_str)] = self._precompile_program(
                self.image["programs"][int(prog_idx)][0]["commands"]
            )
        self._verify_progs: dict[int, tuple[np.ndarray, list[tuple[int, int]]]] = {}
        for t_str, prog_idx in (self.image.get("verifyBatches") or {}).items():
            self._verify_progs[int(t_str)] = self._precompile_program(
                self.image["programs"][int(prog_idx)][0]["commands"]
            )
        self.dflash_feat_buf = (
            self.buffers[int(self.image["dflashFeat"])]
            if "dflashFeat" in self.image
            else 0
        )
        self._in_buf = self.buffers[int(self.image["input"])]
        self._tok_buf = (
            self.buffers[int(self.image["output"])]
            if self.last == self.num_layers
            else 0
        )
        self._out_buf = (
            self.buffers[int(self.image["logits"])]
            if self.last == self.num_layers
            else self.buffers[int(self.image["output"])]
        )
        elapsed = time.perf_counter() - t0
        print(
            f"[muse-worker] Ready on {self.adapter} ({self.backend}) "
            f"layers=[{self.first},{self.last}) loaded in {elapsed:.1f}s "
            f"({self.loaded_bytes / 1e9:.2f} GB weights)",
            flush=True,
        )

    def _load_buffers(self) -> None:
        chunk_cap = 16 << 20
        total_loaded = 0
        open_files: dict[str, Any] = {}
        try:
            for b in self.image["buffers"]:
                size = int(b["size"])
                handle = int(self.lib.yg_buffer(self.gpu, size, int(b["usage"])))
                if not handle:
                    raise RuntimeError(f"yg_buffer failed (size={size})")
                self.buffers.append(handle)
                st = b.get("safetensors")
                if st:
                    rel = str(st["path"])
                    f = open_files.get(rel)
                    if f is None:
                        f = (self.model_dir / rel).open("rb")
                        open_files[rel] = f
                    file_off = int(st["offset"])
                    length = int(st["length"])
                    f.seek(file_off)
                    done = 0
                    while done < length:
                        want = min(chunk_cap, length - done)
                        raw = f.read(want)
                        if len(raw) != want:
                            raise RuntimeError(f"Short read on {rel} at {file_off + done}")
                        if not self.lib.yg_write(self.gpu, handle, done, raw, want):
                            raise RuntimeError(f"yg_write failed for {st['tensor']}")
                        done += want
                    total_loaded += length
            if not self.lib.yg_wait(self.gpu):
                raise RuntimeError("yg_wait failed after weight upload")
        finally:
            for f in open_files.values():
                f.close()
        self.loaded_bytes = total_loaded

    def _compile_pipelines(self) -> None:
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        src_cache: dict[str, bytes] = {}
        for sh in self.image["shaders"]:
            entry = str(sh["entry"])
            if entry in ("argmax_vocab", "sample_top_k_top_p") or sh.get("kernel") in (
                "sample_greedy",
                "sample_top_k_top_p",
            ):
                self.pipelines.append(0)
                continue
            if self.backend == "vulkan":
                spirv = sh.get("spirv")
                if not spirv:
                    raise RuntimeError(f"Missing SPIR-V for shader {sh.get('kernel')} (is glslc installed?)")
                btypes = sh.get("bindings") or []
                uniforms = (ctypes.c_uint32 * len(btypes))(
                    *(1 if bt == "uniform" else 0 for bt in btypes)
                )
                words = (ctypes.c_uint32 * len(spirv))(*spirv)
                pid = int(
                    self.lib.yg_spirv(
                        self.gpu, words, len(spirv), entry.encode("utf-8"), uniforms, len(btypes)
                    )
                )
            else:
                sf = str(sh["sourceFile"])
                if sf not in src_cache:
                    p = Path(sf)
                    if not p.is_file():
                        p = METAL_PACKED_DIR / sf
                    src_cache[sf] = p.read_bytes()
                tg = sh.get("threads") or [128, 1, 1]
                threads = (ctypes.c_uint32 * 3)(int(tg[0]), int(tg[1]), int(tg[2]))
                pid = int(
                    self.lib.metal_pipeline(
                        self.gpu, src_cache[sf], entry.encode("utf-8"), threads, null_u32, 0, null_u32, 0
                    )
                )
            if not pid:
                raise RuntimeError(f"Failed to compile {self.backend} shader {entry!r}")
            self.pipelines.append(pid)

    def _create_bindings(self) -> None:
        for sh_idx, entries in self.image["bindings"]:
            pid = self.pipelines[sh_idx]
            if not pid:
                self.bindings.append(0)
                continue
            flat: list[int] = []
            for j in range(0, len(entries), 3):
                flat.append(self.buffers[entries[j]])
                flat.append(int(entries[j + 1]))
                flat.append(int(entries[j + 2]))
            arr = (ctypes.c_uint32 * len(flat))(*flat)
            bid = int(self.lib.yg_bind(self.gpu, pid, arr, len(entries) // 3))
            if not bid:
                raise RuntimeError("yg_bind failed")
            self.bindings.append(bid)

    def _precompile_program(
        self, commands: list[Any]
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Pre-build uint32 command array and record `(row_idx, col_idx)` slots for `position`."""
        cmds: list[list[int]] = []
        pos_slots: list[tuple[int, int]] = []
        for op in commands:
            if isinstance(op, dict) and op.get("op") == "sample":
                continue
            push = list(op.get("push") or ())
            pos_words = {
                int(pp["word"])
                for pp in (op.get("pushPatches") or ())
                if pp.get("var") == "position"
            }
            if push:
                padded = push + [0] * ((4 - len(push) % 4) % 4)
                for off in range(0, len(padded), 4):
                    row_idx = len(cmds)
                    for k in range(4):
                        if (off + k) in pos_words:
                            pos_slots.append((row_idx, 2 + k))
                    cmds.append([
                        _YG_CMD_PUSH_4,
                        off,
                        int(padded[off]) & 0xFFFFFFFF,
                        int(padded[off + 1]) & 0xFFFFFFFF,
                        int(padded[off + 2]) & 0xFFFFFFFF,
                        int(padded[off + 3]) & 0xFFFFFFFF,
                    ])
            gx, gy, gz = op["grid"]
            cmds.append([
                _YG_CMD_DISPATCH,
                self.bindings[int(op["binding"])],
                int(gx),
                int(gy),
                int(gz),
                0,
            ])
        return np.asarray(cmds, dtype=np.uint32), pos_slots

    def get_nvfp4_triplet_handles(self, key: str) -> tuple[int, int, int]:
        """Return `(W, S, S2)` GPU buffer handles for a target NVFP4 weight triplet."""
        by_tensor = {
            b["safetensors"]["tensor"]: self.buffers[idx]
            for idx, b in enumerate(self.image["buffers"])
            if "safetensors" in b
        }
        prefix = "model.language_model.embed_tokens" if key == "embed" else key
        return (
            by_tensor[f"{prefix}.weight"],
            by_tensor[f"{prefix}.weight_scale"],
            by_tensor[f"{prefix}.weight_scale_2"],
        )

    def verify_block(self, pos: int, token_ids: list[int]) -> tuple[list[int], float]:
        """Run batched target verification for `B = len(token_ids)` tokens and return `B` greedy predictions."""
        B = len(token_ids)
        if B not in self._verify_progs:
            raise ValueError(f"Unsupported verify batch size B={B}")
        raw = struct.pack(f"<{B}I", *(int(t) for t in token_ids))
        with self._lock:
            if not self.lib.yg_write(self.gpu, self._in_buf, 0, raw, len(raw)):
                raise RuntimeError("yg_write verify_block failed")
            cmd_arr, pos_slots = self._verify_progs[B]
            pos_u32 = int(pos) & 0xFFFFFFFF
            for r_idx, c_idx in pos_slots:
                cmd_arr[r_idx, c_idx] = pos_u32
            gpu_ms = ctypes.c_double(0.0)
            t_exec = time.perf_counter()
            ok = self.lib.yg_execute(
                self.gpu,
                cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(cmd_arr),
                0,
                ctypes.byref(gpu_ms),
            )
            if not ok or not self.lib.yg_wait(self.gpu):
                raise RuntimeError("verify_block yg_execute failed")
            exec_ms = (time.perf_counter() - t_exec) * 1000.0
            tok_arr = np.empty(B, dtype=np.uint32)
            if not self.lib.yg_map(
                self.gpu, self._tok_buf, tok_arr.ctypes.data_as(ctypes.c_void_p), B * 4
            ):
                raise RuntimeError("verify_block yg_map token failed")
            return [int(x) for x in tok_arr], exec_ms

    def reset(self) -> None:
        with self._lock:
            zero_chunk = bytes(4 << 20)
            for idx in self.image.get("reset") or ():
                buf_id = self.buffers[int(idx)]
                size = int(self.image["buffers"][int(idx)]["size"])
                done = 0
                while done < size:
                    want = min(len(zero_chunk), size - done)
                    self.lib.yg_write(self.gpu, buf_id, done, zero_chunk, want)
                    done += want
            self.lib.yg_wait(self.gpu)

    def step(
        self,
        pos: int,
        payload: bytes,
        *,
        seq_len: int = 1,
        include_head: bool = True,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[bytes, float]:
        with self._lock:
            if not self.lib.yg_write(self.gpu, self._in_buf, 0, payload, len(payload)):
                raise RuntimeError("yg_write input failed")

            if include_head:
                if seq_len != 1:
                    raise ValueError("include_head=True requires seq_len=1")
                cmd_arr, pos_slots = self._decode_prog
            else:
                if seq_len not in self._prefill_progs:
                    raise ValueError(f"Unsupported prefill seq_len={seq_len}")
                cmd_arr, pos_slots = self._prefill_progs[seq_len]

            pos_u32 = int(pos) & 0xFFFFFFFF
            for r_idx, c_idx in pos_slots:
                cmd_arr[r_idx, c_idx] = pos_u32

            gpu_ms = ctypes.c_double(0.0)
            t_exec = time.perf_counter()
            ok = self.lib.yg_execute(
                self.gpu,
                cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(cmd_arr),
                0,
                ctypes.byref(gpu_ms),
            )
            if not ok or not self.lib.yg_wait(self.gpu):
                raise RuntimeError("yg_execute failed")
            exec_ms = (time.perf_counter() - t_exec) * 1000.0

            if self.last == self.num_layers:
                if not include_head:
                    return b"", exec_ms
                if temperature <= 0.0:
                    tok_arr = np.empty(1, dtype=np.uint32)
                    if not self.lib.yg_map(
                        self.gpu,
                        self._tok_buf,
                        tok_arr.ctypes.data_as(ctypes.c_void_p),
                        4,
                    ):
                        raise RuntimeError("yg_map token failed")
                    return struct.pack("<I", int(tok_arr[0])), exec_ms
                logits = np.empty(self.vocab, dtype=np.float32)
                if not self.lib.yg_map(
                    self.gpu,
                    self._out_buf,
                    logits.ctypes.data_as(ctypes.c_void_p),
                    logits.nbytes,
                ):
                    raise RuntimeError("yg_map logits failed")
                tok = _sample_logits(logits, temperature=temperature, top_p=top_p)
                return struct.pack("<I", tok), exec_ms

            hidden_buf = np.empty(seq_len * self.hidden, dtype=np.float32)
            if not self.lib.yg_map(
                self.gpu,
                self._out_buf,
                hidden_buf.ctypes.data_as(ctypes.c_void_p),
                hidden_buf.nbytes,
            ):
                raise RuntimeError("yg_map hidden failed")
            return hidden_buf.tobytes(), exec_ms

    def close(self) -> None:
        if self.gpu:
            self.lib.yg_close(self.gpu)
            self.gpu = None


class _NoDelayHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def finish_request(self, request, client_address):
        try:
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        super().finish_request(request, client_address)


def _run_worker(args: argparse.Namespace) -> int:
    engine = MuseGlimmerStageEngine(
        args.model_dir,
        first=args.first,
        last=args.last,
        backend=args.backend,
        context=args.context,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({
                    "ok": True,
                    "backend": engine.backend,
                    "adapter": engine.adapter,
                    "first": engine.first,
                    "last": engine.last,
                    "layers": engine.num_layers,
                    "hidden": engine.hidden,
                    "vocab": engine.vocab,
                    "context": engine.context,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen) if clen > 0 else b""
            if parsed.path == "/reset":
                engine.reset()
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/step":
                qs = parse_qs(parsed.query)
                pos = int(qs.get("pos", ["0"])[0])
                seq_len = int(qs.get("seq_len", ["1"])[0])
                include_head = qs.get("head", ["1"])[0] != "0"
                temp = float(qs.get("temperature", ["0.0"])[0])
                top_p = float(qs.get("top_p", ["0.95"])[0])
                out, gpu_ms = engine.step(
                    pos,
                    raw,
                    seq_len=seq_len,
                    include_head=include_head,
                    temperature=temp,
                    top_p=top_p,
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-GPU-Ms", f"{gpu_ms:.3f}")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_error(404)

    server = _NoDelayHTTPServer((args.host, args.port), Handler)
    print(f"[muse-worker] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
    return 0


class StageClient:
    """Persistent TCP_NODELAY HTTP client to one Muse-Glimmer stage worker."""

    def __init__(self, url: str) -> None:
        parsed = urlparse(url)
        self.url = url.rstrip("/")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 80
        self._conn: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        if self._conn is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=120)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            self._conn = conn
        return self._conn

    def health(self) -> dict[str, Any]:
        conn = self._connect()
        conn.request("GET", "/health")
        resp = conn.getresponse()
        return json.loads(resp.read().decode("utf-8"))

    def _precompile_program(
        self, commands: list[Any]
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Pre-build uint32 command array and record `(row_idx, col_idx)` slots for `position`."""
        cmds: list[list[int]] = []
        pos_slots: list[tuple[int, int]] = []
        for op in commands:
            if isinstance(op, dict) and op.get("op") == "sample":
                continue
            push = list(op.get("push") or ())
            pos_words = {
                int(pp["word"])
                for pp in (op.get("pushPatches") or ())
                if pp.get("var") == "position"
            }
            if push:
                padded = push + [0] * ((4 - len(push) % 4) % 4)
                for off in range(0, len(padded), 4):
                    row_idx = len(cmds)
                    for k in range(4):
                        if (off + k) in pos_words:
                            pos_slots.append((row_idx, 2 + k))
                    cmds.append([
                        _YG_CMD_PUSH_4,
                        off,
                        int(padded[off]) & 0xFFFFFFFF,
                        int(padded[off + 1]) & 0xFFFFFFFF,
                        int(padded[off + 2]) & 0xFFFFFFFF,
                        int(padded[off + 3]) & 0xFFFFFFFF,
                    ])
            gx, gy, gz = op["grid"]
            cmds.append([
                _YG_CMD_DISPATCH,
                self.bindings[int(op["binding"])],
                int(gx),
                int(gy),
                int(gz),
                0,
            ])
        return np.asarray(cmds, dtype=np.uint32), pos_slots

    def get_nvfp4_triplet_handles(self, key: str) -> tuple[int, int, int]:
        """Return `(W, S, S2)` GPU buffer handles for a target NVFP4 weight triplet."""
        by_tensor = {
            b["safetensors"]["tensor"]: self.buffers[idx]
            for idx, b in enumerate(self.image["buffers"])
            if "safetensors" in b
        }
        prefix = "model.language_model.embed_tokens" if key == "embed" else key
        return (
            by_tensor[f"{prefix}.weight"],
            by_tensor[f"{prefix}.weight_scale"],
            by_tensor[f"{prefix}.weight_scale_2"],
        )

    def verify_block(self, pos: int, token_ids: list[int]) -> tuple[list[int], float]:
        """Run batched target verification for `B = len(token_ids)` tokens and return `B` greedy predictions."""
        B = len(token_ids)
        if B not in self._verify_progs:
            raise ValueError(f"Unsupported verify batch size B={B}")
        raw = struct.pack(f"<{B}I", *(int(t) for t in token_ids))
        with self._lock:
            if not self.lib.yg_write(self.gpu, self._in_buf, 0, raw, len(raw)):
                raise RuntimeError("yg_write verify_block failed")
            cmd_arr, pos_slots = self._verify_progs[B]
            pos_u32 = int(pos) & 0xFFFFFFFF
            for r_idx, c_idx in pos_slots:
                cmd_arr[r_idx, c_idx] = pos_u32
            gpu_ms = ctypes.c_double(0.0)
            t_exec = time.perf_counter()
            ok = self.lib.yg_execute(
                self.gpu,
                cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(cmd_arr),
                0,
                ctypes.byref(gpu_ms),
            )
            if not ok or not self.lib.yg_wait(self.gpu):
                raise RuntimeError("verify_block yg_execute failed")
            exec_ms = (time.perf_counter() - t_exec) * 1000.0
            tok_arr = np.empty(B, dtype=np.uint32)
            if not self.lib.yg_map(
                self.gpu, self._tok_buf, tok_arr.ctypes.data_as(ctypes.c_void_p), B * 4
            ):
                raise RuntimeError("verify_block yg_map token failed")
            return [int(x) for x in tok_arr], exec_ms

    def reset(self) -> None:
        conn = self._connect()
        conn.request("POST", "/reset", body=b"", headers={"Content-Length": "0"})
        resp = conn.getresponse()
        resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Reset failed on {self.url}: {resp.status}")

    def step(
        self,
        pos: int,
        payload: bytes,
        *,
        seq_len: int = 1,
        include_head: bool = True,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[bytes, float]:
        conn = self._connect()
        head_flag = 1 if include_head else 0
        path = f"/step?pos={pos}&seq_len={seq_len}&head={head_flag}&temperature={temperature}&top_p={top_p}"
        conn.request(
            "POST",
            path,
            body=payload,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(payload)),
            },
        )
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Step failed on {self.url}: {resp.status} {data!r}")
        gpu_ms = float(resp.getheader("X-GPU-Ms", "0.0"))
        return data, gpu_ms


class DistributedMuseGlimmer:
    """Drives 1..N stage workers to generate text from Muse-Glimmer-1.5-NVFP4."""

    def __init__(self, tokenizer_path: str | Path, stage_urls: list[str]) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.stages = [StageClient(u) for u in stage_urls]
        self.stage_info = [s.health() for s in self.stages]
        self.stop_ids = {
            tok_id
            for tok in ("<|end_of_text|>", "<|eot|>")
            if (tok_id := self.tokenizer.token_to_id(tok)) is not None
        }
        self.stop_ids.add(200001)

    def format_prompt(self, user_prompt: str, *, system: str | None = None, direct: bool = True) -> list[int]:
        parts = ["<|begin_of_text|>"]
        if system:
            parts.append(f"<|start|>system<|message|>{system}<|eot|>")
        parts.append(f"<|start|>user<|message|>{user_prompt}<|eot|>")
        if direct:
            parts.append("<|start|>assistant to=user<|message|>")
        else:
            parts.append("<|start|>assistant")
        text = "".join(parts)
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def generate(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        on_token: Any = None,
    ) -> dict[str, Any]:
        for st in self.stages:
            st.reset()

        stage_gpu_ms = [0.0 for _ in self.stages]
        t_prefill_start = time.perf_counter()
        next_tok = 0
        # Batched prefill for all prompt tokens except the final one (skips lm_head!)
        prefix = prompt_ids[:-1]
        pos = 0
        while pos < len(prefix):
            rem = len(prefix) - pos
            chunk = next((b for b in (32, 16, 8, 4, 1) if b <= rem), 1)
            payload = struct.pack(f"<{chunk}I", *(int(t) for t in prefix[pos : pos + chunk]))
            for i, st in enumerate(self.stages):
                payload, ms = st.step(
                    pos,
                    payload,
                    seq_len=chunk,
                    include_head=False,
                    temperature=temperature,
                    top_p=top_p,
                )
                stage_gpu_ms[i] += ms
            pos += chunk

        # Final prompt token runs with include_head=True to sample first output token
        payload = struct.pack("<I", int(prompt_ids[-1]))
        for i, st in enumerate(self.stages):
            payload, ms = st.step(
                len(prompt_ids) - 1,
                payload,
                seq_len=1,
                include_head=True,
                temperature=temperature,
                top_p=top_p,
            )
            stage_gpu_ms[i] += ms
        next_tok = struct.unpack("<I", payload)[0]
        prefill_s = time.perf_counter() - t_prefill_start

        generated: list[int] = []
        decode_gpu_ms = [0.0 for _ in self.stages]
        t_decode_start = time.perf_counter()
        pos = len(prompt_ids)
        for _ in range(max_tokens):
            if next_tok in self.stop_ids:
                break
            generated.append(next_tok)
            if on_token is not None:
                on_token(next_tok)
            if len(generated) >= max_tokens:
                break
            payload = struct.pack("<I", int(next_tok))
            for i, st in enumerate(self.stages):
                payload, ms = st.step(pos, payload, temperature=temperature, top_p=top_p)
                decode_gpu_ms[i] += ms
            next_tok = struct.unpack("<I", payload)[0]
            pos += 1
        decode_s = time.perf_counter() - t_decode_start

        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        return {
            "text": text,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(generated),
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "prefill_tps": len(prompt_ids) / max(prefill_s, 1e-6),
            "decode_tps": max(0, len(generated) - 1) / max(decode_s, 1e-6) if len(generated) > 1 else 0.0,
            "decode_gpu_ms_per_tok": [
                ms / max(1, len(generated) - 1) for ms in decode_gpu_ms
            ],
            "stages": self.stage_info,
        }


def _run_generate(args: argparse.Namespace) -> int:
    urls = [u.strip() for u in args.stages.split(",") if u.strip()]
    tok_path = Path(args.tokenizer).expanduser().resolve()
    client = DistributedMuseGlimmer(tok_path, urls)
    prompt_ids = client.format_prompt(args.prompt, system=args.system, direct=not args.think)
    print(f"Prompt tokens: {len(prompt_ids)} | Stages: {len(urls)}", flush=True)
    for info in client.stage_info:
        print(
            f"  - {info['adapter']} ({info['backend']}): layers [{info['first']}, {info['last']})",
            flush=True,
        )
    print("\n--- Response ---", flush=True)

    prev = ""
    acc: list[int] = []

    def _stream(tok_id: int) -> None:
        nonlocal prev
        acc.append(tok_id)
        cur = client.tokenizer.decode(acc, skip_special_tokens=False)
        delta = cur[len(prev):]
        prev = cur
        sys.stdout.write(delta)
        sys.stdout.flush()

    res = client.generate(
        prompt_ids,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        on_token=_stream,
    )
    print(
        f"\n\n--- Stats ---\n"
        f"Prefill: {res['prompt_tokens']} tok in {res['prefill_s']:.2f}s ({res['prefill_tps']:.2f} tok/s)\n"
        f"Decode:  {res['generated_tokens']} tok in {res['decode_s']:.2f}s ({res['decode_tps']:.2f} tok/s)\n"
        f"Per-stage GPU ms/tok: {[round(x, 2) for x in res['decode_gpu_ms_per_tok']]}",
        flush=True,
    )
    return 0


def _detect_m5_metal4() -> bool:
    import platform
    if platform.system() != "Darwin":
        return False
    try:
        major = int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return False
    if major < 26:
        return False
    res = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip().startswith("Apple M5")


def pull_muse_glimmer_nvfp4(
    dest_dir: str | Path | None = None,
    *,
    include_drafter: bool = True,
) -> tuple[Path, Path | None]:
    """Download `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (and optional DFlash-2 drafter)."""
    base = (
        Path(dest_dir).expanduser().resolve()
        if dest_dir
        else (Path.home() / ".cache" / "ygaraty" / "models" / "Muse-Glimmer-1.5-30B-NVFP4")
    )
    base.mkdir(parents=True, exist_ok=True)
    model_files = [
        "config.json",
        "generation_config.json",
        "hf_quant_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model-00001-of-00005.safetensors",
        "model-00002-of-00005.safetensors",
        "model-00003-of-00005.safetensors",
        "model-00004-of-00005.safetensors",
        "model-00005-of-00005.safetensors",
    ]
    for fname in model_files:
        url = f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/resolve/main/{fname}"
        out = base / fname
        print(f"[muse-pull] {fname} -> {out}", flush=True)
        subprocess.run(["curl", "-C", "-", "-fSL", url, "-o", str(out)], check=True)

    drafter_dir: Path | None = None
    if include_drafter:
        drafter_dir = base.parent / "Muse-Glimmer-1.5-30B-NVFP4-assistant"
        drafter_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "hf_quant_config.json", "model.safetensors.index.json", "model.safetensors"):
            url = f"https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/resolve/main/{fname}"
            out = drafter_dir / fname
            print(f"[muse-pull] drafter/{fname} -> {out}", flush=True)
            subprocess.run(["curl", "-C", "-", "-fSL", url, "-o", str(out)], check=True)
    return base, drafter_dir


def _run_serve(args: argparse.Namespace) -> int:
    gen_lock = threading.Lock()
    local_engine = None
    local_drafter = None
    local_tok = None
    client = None

    if args.model_dir:
        from tokenizers import Tokenizer
        from ygaraty.backends.webgpu.checkpoints.safetensors_index import read_safetensors_dir
        from ygaraty.models.muse_dflash2 import MuseDFlash2Drafter

        model_dir = Path(args.model_dir).expanduser().resolve()
        drafter_dir = (
            Path(args.drafter_dir).expanduser().resolve()
            if args.drafter_dir
            else (model_dir.parent / "Muse-Glimmer-1.5-30B-NVFP4-assistant")
        )
        has_drafter = drafter_dir.is_dir() and (drafter_dir / "model.safetensors").is_file()
        use_tensor = _detect_m5_metal4() if args.tensor_gemm == "auto" else (args.tensor_gemm == "on")
        tap_layers: tuple[int, ...] = ()
        verify_sizes: tuple[int, ...] = ()
        if has_drafter:
            dc = read_safetensors_dir(drafter_dir).config["dflash_config"]
            tap_layers = tuple(int(x) for x in dc["target_layer_ids"])
            block_size = int(dc.get("block_size", 16))
            verify_sizes = (8, block_size) if block_size > 8 else (block_size,)

        local_engine = MuseGlimmerStageEngine(
            model_dir,
            first=0,
            last=52,
            backend="metal",
            context=args.context,
            use_tensor_gemm=use_tensor,
            dflash_tap_layers=tap_layers,
            verify_batches=verify_sizes,
        )
        if has_drafter:
            local_drafter = MuseDFlash2Drafter(
                drafter_dir, local_engine, use_tensor_gemm=use_tensor
            )
        local_tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        stage_info = [{
            "adapter": local_engine.adapter,
            "backend": local_engine.backend,
            "first": 0,
            "last": 52,
            "dflash2": has_drafter,
            "metal4_tensor_ops": use_tensor,
        }]
    else:
        urls = [u.strip() for u in (args.stages or "").split(",") if u.strip()]
        if not urls or not args.tokenizer:
            raise ValueError("Provide either --model-dir (local single-worker) or --stages + --tokenizer")
        tok_path = Path(args.tokenizer).expanduser().resolve()
        client = DistributedMuseGlimmer(tok_path, urls)
        stage_info = client.stage_info

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/models"):
                payload = (
                    {"ok": True, "model": "muse-glimmer-1.5-30b-nvfp4", "stages": stage_info}
                    if self.path == "/health"
                    else {"object": "list", "data": [{"id": "muse-glimmer-1.5-30b-nvfp4", "object": "model"}]}
                )
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            messages = req.get("messages") or []
            sys_msg = next((m["content"] for m in messages if m.get("role") == "system"), None)
            user_msg = "\n".join(
                m["content"] for m in messages if m.get("role") == "user" and isinstance(m.get("content"), str)
            )
            max_tokens = int(req.get("max_tokens", 512))
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))

            with gen_lock:
                if local_engine is not None and local_tok is not None:
                    from ygaraty.models.muse_dflash2 import run_local_session_generate
                    res = run_local_session_generate(
                        local_engine,
                        local_drafter,
                        local_tok,
                        user_msg,
                        system=sys_msg,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                    )
                else:
                    assert client is not None
                    prompt_ids = client.format_prompt(user_msg, system=sys_msg, direct=True)
                    res = client.generate(
                        prompt_ids, max_tokens=max_tokens, temperature=temperature, top_p=top_p
                    )
            out = {
                "id": f"chatcmpl-muse-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "muse-glimmer-1.5-30b-nvfp4",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": res["text"]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["generated_tokens"],
                    "total_tokens": res["prompt_tokens"] + res["generated_tokens"],
                },
            }
            body = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = _NoDelayHTTPServer((args.host, args.port), Handler)
    print(f"[muse-serve] OpenAI API on http://{args.host}:{args.port}/v1/chat/completions", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if local_drafter is not None:
            local_drafter.close()
        if local_engine is not None:
            local_engine.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B-NVFP4 Distributed Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("worker", help="Run one Metal or Vulkan stage worker")
    pw.add_argument("--model-dir", required=True)
    pw.add_argument("--first", type=int, required=True)
    pw.add_argument("--last", type=int, required=True)
    pw.add_argument("--backend", choices=("metal", "vulkan"), required=True)
    pw.add_argument("--context", type=int, default=8192)
    pw.add_argument("--host", default="0.0.0.0")
    pw.add_argument("--port", type=int, default=8761)

    pg = sub.add_parser("generate", help="Run a generation prompt across stage workers")
    pg.add_argument("--tokenizer", required=True)
    pg.add_argument("--stages", required=True, help="Comma-separated stage worker URLs")
    pg.add_argument("--prompt", required=True)
    pg.add_argument("--system", default=None)
    pg.add_argument("--max-tokens", type=int, default=128)
    pg.add_argument("--temperature", type=float, default=0.0)
    pg.add_argument("--top-p", type=float, default=0.95)
    pg.add_argument("--think", action="store_true")

    ps = sub.add_parser("serve", help="Serve OpenAI-compatible /v1/chat/completions")
    ps.add_argument("--model-dir", default=None, help="Local Muse-Glimmer NVFP4 dir (single-worker + DFlash-2)")
    ps.add_argument("--drafter-dir", default=None, help="Optional DFlash-2 assistant dir (auto-discovered by default)")
    ps.add_argument("--context", type=int, default=8192)
    ps.add_argument("--tensor-gemm", choices=("auto", "on", "off"), default="auto")
    ps.add_argument("--tokenizer", default=None, help="Tokenizer path for distributed --stages mode")
    ps.add_argument("--stages", default=None, help="Comma-separated stage worker URLs for distributed mode")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8080)

    pp = sub.add_parser("pull", help="Download Muse-Glimmer-1.5-30B-NVFP4 (+ DFlash-2 assistant)")
    pp.add_argument("--dest", default=None)
    pp.add_argument("--no-drafter", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "worker":
        return _run_worker(args)
    if args.cmd == "generate":
        return _run_generate(args)
    if args.cmd == "pull":
        pull_muse_glimmer_nvfp4(args.dest, include_drafter=not args.no_drafter)
        return 0
    return _run_serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
