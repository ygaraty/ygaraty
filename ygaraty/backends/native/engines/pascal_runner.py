"""Native Apple Metal runner for `aspaslabs/pascal-mini-base` (`aspas_rlm_v11`).

Implements the recurrent Mixture-of-Experts Transformer with true multi-slot
continuous batching (`B <= 8` concurrent requests sharing one weight read):
  - 2 dense prelude layers (`prelude.{0,1}`)
  - 4 sparse MoE core layers (`core.blocks.{0..3}`) executed `R=2` passes
    (weight-tied attention/norms/experts, untied FP32 routers per pass,
     learned `core.alpha[r]` reinjection + `core.loop_embed[r]` conditioning)
  - 2 dense coda layers (`coda.{0,1}`) + tied `embed.weight` LM head
  - 12 distinct logical KV caches × `num_slots` independent conversation slots
    (global at logical layers [1, 5, 9, 11], sliding window 2048 elsewhere).
"""

from __future__ import annotations

import collections
import ctypes
import mmap
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ygaraty.checkpoints.safetensors_index import read_safetensors_dir
from ygaraty.compiler.kernel_registry import METAL_PACKED_DIR

METAL_KERNEL_PATH = METAL_PACKED_DIR / "pascal_rlm.metal"
_YG_CMD_DISPATCH = 0
_YG_CMD_PUSH_4 = 4
_USAGE_STORAGE = 140


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _sample_logits(logits: np.ndarray, temperature: float, top_p: float) -> int:
    if temperature <= 0.0:
        return int(np.argmax(logits))
    scaled = (logits - float(np.max(logits))) / max(temperature, 1e-5)
    probs = np.exp(scaled)
    probs /= float(np.sum(probs))
    if 0.0 < top_p < 1.0:
        idx = np.argsort(probs)[::-1]
        csum = np.cumsum(probs[idx])
        cutoff = int(np.searchsorted(csum, top_p)) + 1
        keep = idx[: max(1, cutoff)]
        p_keep = probs[keep]
        p_keep /= float(np.sum(p_keep))
        return int(np.random.choice(keep, p=p_keep))
    return int(np.random.choice(len(probs), p=probs))


def pull_pascal_mini_base(dest_dir: str | Path | None = None) -> Path:
    """Download `aspaslabs/pascal-mini-base` (4.39 GB FP32 safetensors + tokenizer)."""
    base = (
        Path(dest_dir).expanduser().resolve()
        if dest_dir is not None
        else (Path.home() / ".cache" / "ygaraty" / "models" / "pascal-mini-base")
    )
    base.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        url = f"https://huggingface.co/aspaslabs/pascal-mini-base/resolve/main/{fname}"
        out = base / fname
        print(f"[pascal-pull] {fname} -> {out}", flush=True)
        subprocess.run(["curl", "-C", "-", "-fSL", url, "-o", str(out)], check=True)
    return base


class PascalMetalEngine:
    """Direct Metal GPU engine for `aspas_rlm_v11` with multi-slot continuous batching."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        context: int = 2048,
        slots: int = 1,
        num_loops: int | None = None,
        batch_sizes: tuple[int, ...] = (1, 4, 8, 16, 32),
    ) -> None:
        from ygaraty.backends.native.native_build import load_packed_metal_lib

        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.ckpt = read_safetensors_dir(self.model_dir)
        cfg = self.ckpt.config
        if cfg.get("architecture") != "aspas_rlm_v11":
            raise ValueError(f"Unsupported Pascal architecture: {cfg.get('architecture')!r}")

        self.cfg = cfg
        self.vocab = int(cfg["vocab_size"])
        self.hidden = int(cfg["hidden_size"])
        self.num_prelude = int(cfg["num_prelude_layers"])
        self.num_core = int(cfg["num_recurrent_layers"])
        self.num_coda = int(cfg["num_coda_layers"])
        self.num_loops = int(num_loops if num_loops is not None else cfg.get("default_num_loops", 2))
        self.logical_layers = self.num_prelude + self.num_core * self.num_loops + self.num_coda
        self.q_heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.num_experts = int(cfg["num_routed_experts"])
        self.expert_inter = int(cfg["expert_intermediate_size"])
        self.shared_inter = int(cfg["shared_expert_intermediate_size"])
        self.dense_inter = int(cfg["dense_intermediate_size"])
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 500000.0))
        self.window = int(cfg.get("sliding_window", 2048))
        self.router_norm_topk = bool(cfg.get("router_norm_topk", True))
        self.global_logical = set(int(x) for x in (cfg.get("global_attention_logical_layers") or (1, 5, 9, 11)))
        self.context = int(context)
        self.num_slots = max(1, min(16, int(slots)))
        self.max_batch = max(*batch_sizes, self.num_slots)
        self.backend = "metal"
        self._lock = threading.Lock()

        self.lib = load_packed_metal_lib()
        self.gpu = self.lib.yg_open()
        if not self.gpu:
            raise RuntimeError("Failed to open Metal GPU")
        name_buf = ctypes.create_string_buffer(256)
        self.lib.yg_name(self.gpu, name_buf)
        self.adapter = name_buf.value.decode("utf-8", errors="replace")

        self._w: dict[str, int] = {}
        self._pipes: dict[str, int] = {}
        self._bind_cache: dict[tuple[str, tuple[int, ...]], int] = {}
        self._buf_sizes: dict[int, int] = {}
        self.loaded_bytes = 0

        self._compile_pipelines()
        self._load_weights()
        self._alloc_scratch_and_kv()
        self._decode_progs: dict[int, np.ndarray] = {
            b: self._build_program(b, include_head=True)
            for b in range(1, self.num_slots + 1)
        }
        self._prefill_progs: dict[int, np.ndarray] = {
            t: self._build_program(t, include_head=False) for t in batch_sizes
        }

        elapsed = time.perf_counter() - t0
        kv_gb = sum(self._buf_sizes[b] for b in (*self._k_caches, *self._v_caches)) / 1e9
        print(
            f"[pascal-metal] Ready on {self.adapter}: {self.logical_layers} logical layers "
            f"({self.num_prelude}+{self.num_core}x{self.num_loops}+{self.num_coda}), "
            f"ctx={self.context}, slots={self.num_slots} (KV={kv_gb:.2f} GB), "
            f"loaded {self.loaded_bytes / 1e9:.2f} GB FP16/FP32 in {elapsed:.2f}s",
            flush=True,
        )

    def _alloc(self, nbytes: int) -> int:
        sz = max(16, int(nbytes))
        h = int(self.lib.yg_buffer(self.gpu, sz, _USAGE_STORAGE))
        if not h:
            raise RuntimeError(f"yg_buffer failed (size={sz})")
        self._buf_sizes[h] = sz
        return h

    def _upload(self, handle: int, data: bytes) -> None:
        chunk_cap = 16 << 20
        done = 0
        total = len(data)
        mv = memoryview(data)
        while done < total:
            want = min(chunk_cap, total - done)
            raw = bytes(mv[done : done + want])
            if not self.lib.yg_write(self.gpu, handle, done, raw, want):
                raise RuntimeError("yg_write failed")
            done += want

    def _compile_pipelines(self) -> None:
        src = METAL_KERNEL_PATH.read_bytes()
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        specs = [
            ("pascal_embed_f16", (256, 1, 1)),
            ("pascal_rms_norm_f32", (128, 1, 1)),
            ("pascal_recurrence_inject", (256, 1, 1)),
            ("pascal_matvec_f16", (128, 1, 1)),
            ("pascal_gemm_small_f16", (128, 1, 1)),
            ("pascal_qkv_rope_store_f16", (self.head_dim // 2, 1, 1)),
            ("pascal_gqa_attn_f16", (128, 1, 1)),
            ("pascal_swiglu_split", (256, 1, 1)),
            ("pascal_moe_router_topk2", (128, 1, 1)),
            ("pascal_moe_gate_up_swiglu_f16", (128, 1, 1)),
            ("pascal_moe_down_accum_f16", (128, 1, 1)),
            ("pascal_argmax", (256, 1, 1)),
        ]
        for entry, (tx, ty, tz) in specs:
            threads = (ctypes.c_uint32 * 3)(tx, ty, tz)
            pid = int(
                self.lib.metal_pipeline(
                    self.gpu, src, entry.encode("utf-8"), threads, null_u32, 0, null_u32, 0
                )
            )
            if not pid:
                raise RuntimeError(f"Failed to compile Pascal Metal pipeline {entry!r}")
            self._pipes[entry] = pid
        if hasattr(self.lib, "metal_flush_archive"):
            self.lib.metal_flush_archive(self.gpu)

    def _load_weights(self) -> None:
        """Load safetensors weights; keep 1D norms/alpha/loop_embed/routers in FP32, matrices in FP16."""
        shard_path = self.ckpt.paths[0]
        total = 0
        with shard_path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for name, t in self.ckpt.tensors.items():
                arr_f32 = np.frombuffer(
                    mm, dtype=np.float32, count=int(np.prod(t.shape)), offset=t.offset
                ).reshape(t.shape)
                keep_f32 = (
                    name.endswith("_norm.weight")
                    or name == "final_norm.weight"
                    or name in ("core.alpha", "core.loop_embed")
                    or name.endswith(".router.weight")
                )
                if keep_f32:
                    raw = np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes()
                elif name.endswith(".experts.w_gate_up") or name.endswith(".experts.w_down"):
                    # Transpose [E, K, N] -> [E, N, K] FP16 for coalesced row-major SIMD matvec
                    raw = np.ascontiguousarray(
                        np.transpose(arr_f32, (0, 2, 1)), dtype=np.float16
                    ).tobytes()
                else:
                    raw = np.ascontiguousarray(arr_f32, dtype=np.float16).tobytes()
                h = self._alloc(len(raw))
                self._upload(h, raw)
                self._w[name] = h
                total += len(raw)
                del arr_f32
        if not self.lib.yg_wait(self.gpu):
            raise RuntimeError("yg_wait failed after Pascal weight upload")
        self.loaded_bytes = total

    def _alloc_scratch_and_kv(self) -> None:
        T = self.max_batch
        D = self.hidden
        q_dim = self.q_heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim

        self._ids = self._alloc(T * 4)
        self._pos_buf = self._alloc(T * 4)
        self._slot_buf = self._alloc(T * 4)
        self._x = self._alloc(T * D * 4)
        self._h0 = self._alloc(T * D * 4)
        self._norm = self._alloc(T * D * 4)
        self._q = self._alloc(T * q_dim * 4)
        self._k = self._alloc(T * kv_dim * 4)
        self._v = self._alloc(T * kv_dim * 4)
        self._attn = self._alloc(T * q_dim * 4)
        self._dense_gu = self._alloc(T * 2 * self.dense_inter * 4)
        self._dense_act = self._alloc(T * self.dense_inter * 4)
        self._shared_gu = self._alloc(T * 2 * self.shared_inter * 4)
        self._shared_act = self._alloc(T * self.shared_inter * 4)
        self._top_idx = self._alloc(T * 2 * 4)
        self._top_w = self._alloc(T * 2 * 4)
        self._moe_act = self._alloc(T * 2 * self.expert_inter * 4)
        self._logits = self._alloc(self.num_slots * self.vocab * 4)
        self._tok = self._alloc(max(16, self.num_slots * 4))

        self._k_caches: list[int] = []
        self._v_caches: list[int] = []
        self._kv_meta: list[tuple[int, int]] = []  # (layer_slots, window)
        for ll in range(self.logical_layers):
            is_global = ll in self.global_logical
            eff_win = 0 if is_global else self.window
            layer_slots = self.context if is_global else min(self.window, self.context)
            kv_bytes = self.num_slots * self.kv_heads * layer_slots * self.head_dim * 2
            self._k_caches.append(self._alloc(kv_bytes))
            self._v_caches.append(self._alloc(kv_bytes))
            self._kv_meta.append((layer_slots, eff_win))

    def _bind(self, pipe_name: str, bufs: list[int]) -> int:
        key = (pipe_name, tuple(bufs))
        bid = self._bind_cache.get(key)
        if bid is None:
            entries = (ctypes.c_uint32 * (len(bufs) * 3))()
            for i, b in enumerate(bufs):
                entries[i * 3 + 0] = b
                entries[i * 3 + 1] = 0
                entries[i * 3 + 2] = self._buf_sizes[b]
            bid = int(self.lib.yg_bind(self.gpu, self._pipes[pipe_name], entries, len(bufs)))
            if not bid:
                raise RuntimeError(f"yg_bind failed for {pipe_name}")
            self._bind_cache[key] = bid
        return bid

    def _emit(
        self,
        cmds: list[list[int]],
        pipe_name: str,
        bufs: list[int],
        grid: tuple[int, int, int],
        push: list[int],
    ) -> None:
        if push:
            padded = push + [0] * ((4 - len(push) % 4) % 4)
            for off in range(0, len(padded), 4):
                cmds.append([
                    _YG_CMD_PUSH_4,
                    off,
                    int(padded[off]) & 0xFFFFFFFF,
                    int(padded[off + 1]) & 0xFFFFFFFF,
                    int(padded[off + 2]) & 0xFFFFFFFF,
                    int(padded[off + 3]) & 0xFFFFFFFF,
                ])
        bid = self._bind(pipe_name, bufs)
        cmds.append([_YG_CMD_DISPATCH, bid, int(grid[0]), int(grid[1]), int(grid[2]), 0])

    def _emit_linear(
        self,
        cmds: list[list[int]],
        w_buf: int,
        x_buf: int,
        y_buf: int,
        N: int,
        K: int,
        T: int,
        *,
        add: bool = False,
    ) -> None:
        flags = 1 if add else 0
        if 2 <= T <= 8:
            # Weight-sharing small-batch GEMM: reads each FP16 weight row ONCE for all T tokens!
            self._emit(
                cmds, "pascal_gemm_small_f16", [w_buf, x_buf, y_buf],
                (_ceildiv(N, 4), 1, 1), [N, K, T, flags],
            )
        else:
            self._emit(
                cmds, "pascal_matvec_f16", [w_buf, x_buf, y_buf],
                (_ceildiv(N, 4), T, 1), [N, K, T, flags],
            )

    def _emit_attention(
        self,
        cmds: list[list[int]],
        prefix: str,
        logical_idx: int,
        x_buf: int,
        T: int,
    ) -> None:
        D = self.hidden
        q_dim = self.q_heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        layer_slots, eff_win = self._kv_meta[logical_idx]

        self._emit(
            cmds, "pascal_rms_norm_f32",
            [x_buf, self._w[f"{prefix}.attn_norm.weight"], self._norm],
            (T, 1, 1), [D, T, _f32_bits(self.rms_eps), 0],
        )
        self._emit_linear(cmds, self._w[f"{prefix}.attn.q_proj.weight"], self._norm, self._q, q_dim, D, T)
        self._emit_linear(cmds, self._w[f"{prefix}.attn.k_proj.weight"], self._norm, self._k, kv_dim, D, T)
        self._emit_linear(cmds, self._w[f"{prefix}.attn.v_proj.weight"], self._norm, self._v, kv_dim, D, T)
        self._emit(
            cmds, "pascal_qkv_rope_store_f16",
            [
                self._q, self._k, self._v,
                self._k_caches[logical_idx], self._v_caches[logical_idx],
                self._pos_buf, self._slot_buf,
            ],
            (max(self.q_heads, self.kv_heads), T, 1),
            [0, T, self.q_heads, self.kv_heads, self.head_dim, layer_slots, eff_win, _f32_bits(self.rope_theta)],
        )
        self._emit(
            cmds, "pascal_gqa_attn_f16",
            [
                self._q,
                self._k_caches[logical_idx], self._v_caches[logical_idx],
                self._attn, self._pos_buf, self._slot_buf,
            ],
            (self.q_heads, T, 1),
            [0, T, self.q_heads, self.kv_heads, self.head_dim, layer_slots, eff_win, 0],
        )
        self._emit_linear(cmds, self._w[f"{prefix}.attn.o_proj.weight"], self._attn, x_buf, D, q_dim, T, add=True)

    def _emit_dense_ffn(self, cmds: list[list[int]], prefix: str, x_buf: int, T: int) -> None:
        D = self.hidden
        I = self.dense_inter
        self._emit(
            cmds, "pascal_rms_norm_f32",
            [x_buf, self._w[f"{prefix}.ffn_norm.weight"], self._norm],
            (T, 1, 1), [D, T, _f32_bits(self.rms_eps), 0],
        )
        self._emit_linear(cmds, self._w[f"{prefix}.ffn.gate_up.weight"], self._norm, self._dense_gu, 2 * I, D, T)
        self._emit(
            cmds, "pascal_swiglu_split",
            [self._dense_gu, self._dense_act],
            (_ceildiv(I, 256), T, 1), [I, T, 0, 0],
        )
        self._emit_linear(cmds, self._w[f"{prefix}.ffn.down.weight"], self._dense_act, x_buf, D, I, T, add=True)

    def _emit_moe_ffn(
        self, cmds: list[list[int]], block_idx: int, pass_idx: int, x_buf: int, T: int
    ) -> None:
        D = self.hidden
        prefix = f"core.blocks.{block_idx}"
        router_name = (
            f"{prefix}.ffn.router.weight"
            if pass_idx == 0
            else f"core.pass_params.{pass_idx - 1}.{block_idx}.router.weight"
        )
        if router_name not in self._w:
            router_name = f"{prefix}.ffn.router.weight"

        self._emit(
            cmds, "pascal_rms_norm_f32",
            [x_buf, self._w[f"{prefix}.ffn_norm.weight"], self._norm],
            (T, 1, 1), [D, T, _f32_bits(self.rms_eps), 0],
        )
        self._emit(
            cmds, "pascal_moe_router_topk2",
            [self._w[router_name], self._norm, self._top_idx, self._top_w],
            (T, 1, 1), [self.num_experts, D, T, 1 if self.router_norm_topk else 0],
        )
        self._emit(
            cmds, "pascal_moe_gate_up_swiglu_f16",
            [self._w[f"{prefix}.ffn.experts.w_gate_up"], self._norm, self._top_idx, self._moe_act],
            (_ceildiv(self.expert_inter, 4), T * 2, 1), [self.expert_inter, D, T, 0],
        )
        self._emit(
            cmds, "pascal_moe_down_accum_f16",
            [self._w[f"{prefix}.ffn.experts.w_down"], self._moe_act, self._top_idx, self._top_w, x_buf],
            (_ceildiv(D, 4), T, 1), [D, self.expert_inter, T, 0],
        )
        SI = self.shared_inter
        self._emit_linear(cmds, self._w[f"{prefix}.ffn.shared.gate_up.weight"], self._norm, self._shared_gu, 2 * SI, D, T)
        self._emit(
            cmds, "pascal_swiglu_split",
            [self._shared_gu, self._shared_act],
            (_ceildiv(SI, 256), T, 1), [SI, T, 0, 0],
        )
        self._emit_linear(cmds, self._w[f"{prefix}.ffn.shared.down.weight"], self._shared_act, x_buf, D, SI, T, add=True)

    def _build_program(self, T: int, *, include_head: bool) -> np.ndarray:
        cmds: list[list[int]] = []
        D = self.hidden

        self._emit(
            cmds, "pascal_embed_f16",
            [self._w["embed.weight"], self._ids, self._h0],
            (_ceildiv(D, 256), T, 1), [D, T, 0, 0],
        )
        ll = 0
        for i in range(self.num_prelude):
            self._emit_attention(cmds, f"prelude.{i}", ll, self._h0, T)
            self._emit_dense_ffn(cmds, f"prelude.{i}", self._h0, T)
            ll += 1

        for r in range(self.num_loops):
            self._emit(
                cmds, "pascal_recurrence_inject",
                [self._x, self._h0, self._w["core.alpha"], self._w["core.loop_embed"], self._x],
                (_ceildiv(D, 256), T, 1), [D, T, r, 1 if r == 0 else 0],
            )
            for b in range(self.num_core):
                self._emit_attention(cmds, f"core.blocks.{b}", ll, self._x, T)
                self._emit_moe_ffn(cmds, b, r, self._x, T)
                ll += 1

        for i in range(self.num_coda):
            self._emit_attention(cmds, f"coda.{i}", ll, self._x, T)
            self._emit_dense_ffn(cmds, f"coda.{i}", self._x, T)
            ll += 1

        if include_head:
            self._emit(
                cmds, "pascal_rms_norm_f32",
                [self._x, self._w["final_norm.weight"], self._norm],
                (T, 1, 1), [D, T, _f32_bits(self.rms_eps), 0],
            )
            self._emit_linear(cmds, self._w["embed.weight"], self._norm, self._logits, self.vocab, D, T)
            self._emit(
                cmds, "pascal_argmax",
                [self._logits, self._tok],
                (T, 1, 1), [self.vocab, 0, 0, 0],
            )
        return np.asarray(cmds, dtype=np.uint32)

    def reset(self) -> None:
        """Reset KV caches (note: causal attention only reads [start_p..pos], so slot reuse is safe)."""
        with self._lock:
            zero = bytes(4 << 20)
            for buf in (*self._k_caches, *self._v_caches):
                size = self._buf_sizes[buf]
                done = 0
                while done < size:
                    want = min(len(zero), size - done)
                    self.lib.yg_write(self.gpu, buf, done, zero, want)
                    done += want
            self.lib.yg_wait(self.gpu)

    def step_batch(
        self,
        token_ids: list[int],
        positions: list[int],
        slot_ids: list[int],
        *,
        include_head: bool = True,
        temperatures: list[float] | None = None,
        top_ps: list[float] | None = None,
        return_logits: bool = False,
    ) -> tuple[list[int] | np.ndarray, float]:
        """Execute a batched prefill or continuous-batched decode step in ONE GPU submit."""
        T = len(token_ids)
        raw_ids = struct.pack(f"<{T}I", *(int(t) for t in token_ids))
        raw_pos = struct.pack(f"<{T}I", *(int(p) for p in positions))
        raw_slots = struct.pack(f"<{T}I", *(int(s) for s in slot_ids))
        with self._lock:
            if not (
                self.lib.yg_write(self.gpu, self._ids, 0, raw_ids, len(raw_ids))
                and self.lib.yg_write(self.gpu, self._pos_buf, 0, raw_pos, len(raw_pos))
                and self.lib.yg_write(self.gpu, self._slot_buf, 0, raw_slots, len(raw_slots))
            ):
                raise RuntimeError("yg_write batch inputs failed")
            cmd_arr = self._decode_progs[T] if include_head else self._prefill_progs[T]
            gpu_ms = ctypes.c_double(0.0)
            t0 = time.perf_counter()
            ok = self.lib.yg_execute(
                self.gpu,
                cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(cmd_arr),
                0,
                ctypes.byref(gpu_ms),
            )
            if not ok or not self.lib.yg_wait(self.gpu):
                raise RuntimeError("Pascal yg_execute failed")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not include_head:
                return [], dt_ms
            needs_sampling = return_logits or (
                temperatures is not None and any(t > 0.0 for t in temperatures)
            )
            if needs_sampling:
                logits = np.empty((T, self.vocab), dtype=np.float32)
                if not self.lib.yg_map(
                    self.gpu, self._logits, logits.ctypes.data_as(ctypes.c_void_p), logits.nbytes
                ):
                    raise RuntimeError("yg_map logits failed")
                if return_logits:
                    return logits, dt_ms
                out_toks: list[int] = []
                for i in range(T):
                    temp = temperatures[i] if temperatures is not None else 0.0
                    tp = top_ps[i] if top_ps is not None else 0.95
                    out_toks.append(_sample_logits(logits[i], temperature=temp, top_p=tp))
                return out_toks, dt_ms
            tok_arr = np.empty(T, dtype=np.uint32)
            if not self.lib.yg_map(
                self.gpu, self._tok, tok_arr.ctypes.data_as(ctypes.c_void_p), T * 4
            ):
                raise RuntimeError("yg_map tok failed")
            return [int(x) for x in tok_arr], dt_ms

    def step(
        self,
        pos: int,
        token_ids: list[int],
        *,
        slot_id: int = 0,
        include_head: bool = True,
        temperature: float = 0.0,
        top_p: float = 0.95,
        return_logits: bool = False,
    ) -> tuple[int | np.ndarray, float]:
        """Single-slot convenience wrapper around `step_batch`."""
        T = len(token_ids)
        positions = [pos + i for i in range(T)]
        slot_ids = [slot_id] * T
        res, dt_ms = self.step_batch(
            token_ids,
            positions,
            slot_ids,
            include_head=include_head,
            temperatures=[temperature] * T,
            top_ps=[top_p] * T,
            return_logits=return_logits,
        )
        if not include_head:
            return 0, dt_ms
        if return_logits:
            assert isinstance(res, np.ndarray)
            return res[0], dt_ms
        assert isinstance(res, list)
        return res[0], dt_ms

    def close(self) -> None:
        if self.gpu:
            self.lib.yg_close(self.gpu)
            self.gpu = None


@dataclass
class _BatchJob:
    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    on_text: Any
    cancel_event: Any
    slot_id: int = -1
    prefill_pos: int = 0
    pos: int = 0
    cur_tok: int = -1
    generated: list[int] = field(default_factory=list)
    emitted_len: int = 0
    t_start: float = field(default_factory=time.perf_counter)
    t_prefill_done: float = 0.0
    finish_reason: str = "stop"
    result: dict[str, Any] | None = None
    error: BaseException | None = None
    done: threading.Event = field(default_factory=threading.Event)


class PascalContinuousBatcher:
    """Continuous-batching scheduler serving up to `engine.num_slots` concurrent streams."""

    def __init__(self, engine: Any, tokenizer: Any) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        eos_id = tokenizer.token_to_id("<|endoftext|>")
        self.stops: set[int] = {eos_id} if eos_id is not None else set()
        self.eos_id = eos_id if eos_id is not None else 0
        self._mu = threading.Lock()
        self._cv = threading.Condition(self._mu)
        self._pending: collections.deque[_BatchJob] = collections.deque()
        self._free_slots: collections.deque[int] = collections.deque(
            range(int(getattr(engine, "num_slots", 1)))
        )
        self._prefilling: list[_BatchJob] = []
        self._decoding: list[_BatchJob] = []
        self._closed = False
        self._thread = threading.Thread(
            target=self._loop, name="pascal-batcher", daemon=True
        )
        self._thread.start()

    def submit(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        on_text: Any = None,
        cancel_event: Any = None,
    ) -> dict[str, Any]:
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            ids = [self.eos_id]
        ctx = int(getattr(self.engine, "context", 2048))
        if len(ids) >= ctx:
            ids = ids[-(ctx - 1) :]
        max_tok = min(int(max_tokens), max(1, ctx - len(ids)))
        job = _BatchJob(
            prompt_ids=list(ids),
            max_tokens=max_tok,
            temperature=float(temperature),
            top_p=float(top_p),
            on_text=on_text,
            cancel_event=cancel_event,
        )
        with self._cv:
            if self._closed:
                raise RuntimeError("Batcher is closed")
            self._pending.append(job)
            self._cv.notify()
        job.done.wait()
        if job.error is not None:
            raise job.error
        assert job.result is not None
        return job.result

    def _emit(self, job: _BatchJob, *, final: bool = False) -> None:
        if job.on_text is None or not job.generated:
            return
        full = self.tokenizer.decode(job.generated, skip_special_tokens=False)
        if not final and full.endswith("\ufffd"):
            return
        if len(full) > job.emitted_len:
            job.on_text(full[job.emitted_len :])
            job.emitted_len = len(full)

    def _finish(self, job: _BatchJob, *, error: BaseException | None = None) -> None:
        if error is not None:
            job.error = error
        else:
            self._emit(job, final=True)
            now = time.perf_counter()
            prefill_s = (
                (job.t_prefill_done - job.t_start)
                if job.t_prefill_done > 0
                else (now - job.t_start)
            )
            decode_s = (now - job.t_prefill_done) if job.t_prefill_done > 0 else 0.0
            job.result = {
                "text": self.tokenizer.decode(job.generated, skip_special_tokens=False),
                "prompt_tokens": len(job.prompt_ids),
                "generated_tokens": len(job.generated),
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "finish_reason": job.finish_reason,
            }
        if job.slot_id >= 0:
            with self._mu:
                self._free_slots.append(job.slot_id)
                job.slot_id = -1
        job.done.set()

    def _loop(self) -> None:
        from ygaraty.backends.native.engines.muse_dflash2 import _has_repetition_loop

        avail = sorted(self.engine._prefill_progs.keys(), reverse=True)
        while True:
            with self._cv:
                while (
                    not self._closed
                    and not self._pending
                    and not self._prefilling
                    and not self._decoding
                ):
                    self._cv.wait()
                if self._closed:
                    break
                while self._pending and self._free_slots:
                    j = self._pending.popleft()
                    if j.cancel_event is not None and j.cancel_event.is_set():
                        self._finish(j)
                        continue
                    j.slot_id = self._free_slots.popleft()
                    j.t_start = time.perf_counter()
                    if len(j.prompt_ids) <= 1:
                        # Single-token prompt goes straight into the next batched decode step!
                        j.pos = 0
                        j.cur_tok = j.prompt_ids[0]
                        self._decoding.append(j)
                    else:
                        self._prefilling.append(j)

            # 1. Advance each prefilling job by 1 chunk (<= 32 tokens) so active decoders never stall
            still_prefilling: list[_BatchJob] = []
            for j in self._prefilling:
                if j.cancel_event is not None and j.cancel_event.is_set():
                    self._finish(j)
                    continue
                prefix_len = len(j.prompt_ids) - 1
                rem = prefix_len - j.prefill_pos
                chunk = next((b for b in avail if b <= rem), 1)
                toks = j.prompt_ids[j.prefill_pos : j.prefill_pos + chunk]
                positions = [j.prefill_pos + k for k in range(chunk)]
                try:
                    self.engine.step_batch(
                        toks, positions, [j.slot_id] * chunk, include_head=False
                    )
                except BaseException as err:
                    self._finish(j, error=err)
                    continue
                j.prefill_pos += chunk
                if j.prefill_pos >= prefix_len:
                    j.pos = prefix_len
                    j.cur_tok = j.prompt_ids[-1]
                    self._decoding.append(j)
                else:
                    still_prefilling.append(j)
            self._prefilling = still_prefilling

            # 2. Execute ONE continuous-batched decode step across ALL active decoding jobs!
            if not self._decoding:
                continue
            active: list[_BatchJob] = []
            for j in self._decoding:
                if j.cancel_event is not None and j.cancel_event.is_set():
                    self._finish(j)
                else:
                    active.append(j)
            self._decoding = []
            if not active:
                continue

            try:
                next_toks, _ = self.engine.step_batch(
                    [j.cur_tok for j in active],
                    [j.pos for j in active],
                    [j.slot_id for j in active],
                    include_head=True,
                    temperatures=[j.temperature for j in active],
                    top_ps=[j.top_p for j in active],
                )
            except BaseException as err:
                for j in active:
                    self._finish(j, error=err)
                continue

            assert isinstance(next_toks, list)
            now = time.perf_counter()
            for j, nxt in zip(active, next_toks):
                if j.t_prefill_done == 0.0:
                    j.t_prefill_done = now
                if nxt in self.stops:
                    j.finish_reason = "stop"
                    self._finish(j)
                    continue
                j.generated.append(nxt)
                self._emit(j)
                if len(j.generated) >= j.max_tokens:
                    j.finish_reason = "length"
                    self._finish(j)
                    continue
                if _has_repetition_loop(j.generated):
                    j.finish_reason = "stop"
                    self._finish(j)
                    continue
                j.pos += 1
                j.cur_tok = nxt
                self._decoding.append(j)

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join(timeout=2.0)


def pascal_generate(
    engine: PascalMetalEngine,
    tokenizer: Any,
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    on_text: Any = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """Plain-text completion for `aspaslabs/pascal-mini-base` (single-slot convenience helper)."""
    from ygaraty.backends.native.engines.muse_dflash2 import _has_repetition_loop

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    stops = {eos_id} if eos_id is not None else set()
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        ids = [eos_id if eos_id is not None else 0]
    if len(ids) >= engine.context:
        ids = ids[-(engine.context - 1) :]

    max_tokens = min(int(max_tokens), max(1, engine.context - len(ids)))

    t_pre = time.perf_counter()
    pos = 0
    prefix = ids[:-1]
    avail = sorted(engine._prefill_progs.keys(), reverse=True)
    while pos < len(prefix):
        if cancel_event is not None and cancel_event.is_set():
            break
        rem = len(prefix) - pos
        chunk = next((b for b in avail if b <= rem), 1)
        engine.step(pos, prefix[pos : pos + chunk], slot_id=0, include_head=False)
        pos += chunk

    cur_tok, _ = engine.step(
        len(ids) - 1, [ids[-1]], slot_id=0, include_head=True, temperature=temperature, top_p=top_p
    )
    assert isinstance(cur_tok, int)
    prefill_s = time.perf_counter() - t_pre

    generated: list[int] = []
    emitted_len = 0

    def _emit(final: bool = False) -> None:
        nonlocal emitted_len
        if on_text is None or not generated:
            return
        full = tokenizer.decode(generated, skip_special_tokens=False)
        if not final and full.endswith("\ufffd"):
            return
        if len(full) > emitted_len:
            on_text(full[emitted_len:])
            emitted_len = len(full)

    if cur_tok not in stops:
        generated.append(cur_tok)
        _emit()

    t_dec = time.perf_counter()
    pos = len(ids)
    while len(generated) < max_tokens and cur_tok not in stops:
        if cancel_event is not None and cancel_event.is_set():
            break
        nxt, _ = engine.step(
            pos, [cur_tok], slot_id=0, include_head=True, temperature=temperature, top_p=top_p
        )
        assert isinstance(nxt, int)
        if nxt in stops:
            break
        generated.append(nxt)
        _emit()
        if _has_repetition_loop(generated):
            break
        pos += 1
        cur_tok = nxt

    _emit(final=True)
    decode_s = time.perf_counter() - t_dec
    finish_reason = "length" if (len(generated) >= max_tokens and cur_tok not in stops) else "stop"
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=False),
        "prompt_tokens": len(ids),
        "generated_tokens": len(generated),
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "finish_reason": finish_reason,
    }
