"""Native Metal DFlash-2 Speculative Drafter for Muse-Glimmer-1.5-30B-NVFP4.

Loads `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash2DraftModel`,
5 NVFP4 layers, 2-tap dynamic convolutions, bidirectional 16-token draft block,
and pairwise BF16 codebook path selector) onto the SAME Metal `yg_*` context as
`MuseGlimmerStageEngine`, sharing:
  - Target `embed_tokens` (NVFP4 + weightless RMSNorm)
  - Target `lm_head` (NVFP4)
  - Target `dflash_feat` hidden-state tap buffer (`target_layer_ids = [1, 13, 25, 37, 49]`)

Zero duplicate embedding/lm_head weights and zero CPU round-trips for hidden states.
"""

from __future__ import annotations

import ctypes
import math
import mmap
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from ygaraty.backends.webgpu.checkpoints.safetensors_index import read_safetensors_dir
from ygaraty.compiler.kernel_registry import METAL_PACKED_DIR
from ygaraty.compiler.stage_ir import _ceildiv

_YG_CMD_DISPATCH = 0
_YG_CMD_PUSH_4 = 4
_TOPK_SPLITS = 64


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


class MuseDFlash2Drafter:
    """5-layer NVFP4 DFlash-2 drafter sharing Metal GPU context with `MuseGlimmerStageEngine`."""

    def __init__(
        self,
        drafter_dir: str | Path,
        target_engine: Any,
        *,
        apply_output_multiplier: bool = False,
        use_tensor_gemm: bool = False,
    ) -> None:
        self.dir = Path(drafter_dir).expanduser().resolve()
        self.target = target_engine
        self.lib = target_engine.lib
        self.gpu = target_engine.gpu
        self.apply_output_multiplier = apply_output_multiplier
        self.use_tensor_gemm = use_tensor_gemm
        self._gemm_pipe = "muse_gemm_tensor_nvfp4" if use_tensor_gemm else "muse_gemm_sg_nvfp4"
        self._gemm_b8_pipe = "muse_gemm_tensor_nvfp4_b8" if use_tensor_gemm else "muse_gemm_sg_nvfp4"
        self._mlp_pipe = (
            "muse_mlp_gate_up_swiglu_tensor_nvfp4"
            if use_tensor_gemm
            else "muse_mlp_gate_up_swiglu_sg_nvfp4"
        )
        self._bf16_pipe = "df_bf16_gemm_tensor" if use_tensor_gemm else "df_bf16_gemm"
        self._bf16_tile_m = 64 if use_tensor_gemm else 32
        self._mlp_tile_m = 32

        t0 = time.perf_counter()
        self.ckpt = read_safetensors_dir(self.dir)
        cfg = self.ckpt.config
        dc = cfg["dflash_config"]

        self.hidden = int(cfg["hidden_size"])
        self.inter = int(cfg["intermediate_size"])
        self.layers = int(cfg["num_hidden_layers"])
        self.heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", self.hidden // self.heads))
        self.vocab = int(cfg["vocab_size"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.rope_theta = float((cfg.get("rope_parameters") or {}).get("rope_theta", 500000.0))
        self.sliding_window = int(cfg.get("sliding_window", 2048))
        self.causal = bool(cfg.get("is_causal", False))
        self.block_size = int(dc.get("block_size", 16))
        self.mask_token_id = int(dc["mask_token_id"])
        self.target_layer_ids = tuple(int(x) for x in dc["target_layer_ids"])
        self.conv_group_size = int(dc.get("conv_group_size", 16))
        self.conv_groups = self.hidden // self.conv_group_size
        self.selector_rank = int(dc.get("selector_rank", 256))
        self.selector_top_k = int(dc.get("selector_top_k", 16))

        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim
        self.max_ctx_batch = max(32, self.block_size)

        # Shared GPU buffer handles from target engine
        self._feat_buf = target_engine.dflash_feat_buf
        self._embed_triplet = target_engine.get_nvfp4_triplet_handles("embed")
        self._lm_head_triplet = target_engine.get_nvfp4_triplet_handles("lm_head")

        # Compile Metal pipelines (reusing muse_glimmer_nvfp4.metal + muse_dflash2.metal)
        self._pipes: dict[str, int] = {}
        self._compile_pipelines()
        if hasattr(self.lib, "metal_flush_archive"):
            self.lib.metal_flush_archive(self.gpu)

        # Allocate GPU buffers & load drafter weights (all except host-mmap'd codebooks)
        self._owned_bufs: list[int] = []
        self._w: dict[str, int] = {}
        self._load_weights()
        self._alloc_scratch_and_kv()

        # Cache bindings by (pipe_name, tuple(buf_ids_with_offsets))
        self._bind_cache: dict[tuple[str, tuple[tuple[int, int, int], ...]], int] = {}
        self._buf_sizes: dict[int, int] = getattr(self, "_buf_sizes", {})

        # Register target's shared buffer sizes for binding descriptors
        for idx, b in enumerate(target_engine.image["buffers"]):
            self._buf_sizes[target_engine.buffers[idx]] = int(b["size"])

        elapsed = time.perf_counter() - t0
        print(
            f"[muse-dflash2] Ready: {self.layers} NVFP4 layers, block_size={self.block_size}, "
            f"taps={list(self.target_layer_ids)}, loaded {self.loaded_bytes / 1e9:.2f} GB in {elapsed:.2f}s",
            flush=True,
        )

    def _alloc(self, size: int) -> int:
        aligned = max(16, 16 * _ceildiv(int(size), 16))
        h = int(self.lib.yg_buffer(self.gpu, aligned, 140))
        if not h:
            raise RuntimeError(f"yg_buffer failed for DFlash2 (size={aligned})")
        self._owned_bufs.append(h)
        if not hasattr(self, "_buf_sizes"):
            self._buf_sizes = {}
        self._buf_sizes[h] = aligned
        return h

    def _compile_pipelines(self) -> None:
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        muse_src = (METAL_PACKED_DIR / "muse_glimmer_nvfp4.metal").read_bytes()
        df_src = (METAL_PACKED_DIR / "muse_dflash2.metal").read_bytes()

        specs = [
            ("muse_embed_nvfp4", muse_src, 128),
            ("muse_matvec_nvfp4", muse_src, 128),
            ("muse_gemm_sg_nvfp4", muse_src, 128),
            ("muse_mlp_gate_up_swiglu_sg_nvfp4", muse_src, 128),
            ("muse_logit_scale_softcap", muse_src, 128),
            ("df_rms_norm_bf16", df_src, 128),
            ("df_head_norm_rope_bf16", df_src, 128),
            ("df_bf16_gemm", df_src, 128),
            ("df_conv_bf16", df_src, 256),
            ("df_kv_store_f16", df_src, 256),
            ("df_attn_f16", df_src, 128),
            ("df_add", df_src, 256),
            ("df_topk_pass1", df_src, 256),
            ("df_topk_pass2", df_src, 256),
        ]
        if self.use_tensor_gemm:
            mt_src = (METAL_PACKED_DIR / "muse_tensor_nvfp4.metal").read_bytes()
            specs.extend([
                ("muse_gemm_tensor_nvfp4", mt_src, 128),
                ("muse_gemm_tensor_nvfp4_b8", mt_src, 128),
                ("muse_mlp_gate_up_swiglu_tensor_nvfp4", mt_src, 128),
                ("df_bf16_gemm_tensor", mt_src, 128),
            ])
        for entry, src, tx in specs:
            threads = (ctypes.c_uint32 * 3)(tx, 1, 1)
            pid = int(
                self.lib.metal_pipeline(
                    self.gpu, src, entry.encode("utf-8"), threads, null_u32, 0, null_u32, 0
                )
            )
            if not pid:
                raise RuntimeError(f"Failed to compile DFlash2 Metal pipeline {entry!r}")
            self._pipes[entry] = pid

    def _load_weights(self) -> None:
        self._buf_sizes = {}
        chunk_cap = 16 << 20
        total = 0
        shard_path = self.ckpt.paths[0]
        self._mm_file = shard_path.open("rb")
        self._mm = mmap.mmap(self._mm_file.fileno(), 0, access=mmap.ACCESS_READ)

        # Host-mmap'd BF16 codebooks (zero GPU VRAM!)
        pred_t = self.ckpt.tensors["candidate_selector.predecessor_codebook"]
        succ_t = self.ckpt.tensors["candidate_selector.successor_codebook"]
        self._pred_cb = np.frombuffer(
            self._mm, dtype=np.uint16, count=self.vocab * self.selector_rank, offset=pred_t.offset
        ).reshape(self.vocab, self.selector_rank)
        self._succ_cb = np.frombuffer(
            self._mm, dtype=np.uint16, count=self.vocab * self.selector_rank, offset=succ_t.offset
        ).reshape(self.vocab, self.selector_rank)

        skip = {
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        }
        for name, t in self.ckpt.tensors.items():
            if name in skip:
                continue
            buf = self._alloc(t.nbytes)
            done = 0
            while done < t.nbytes:
                want = min(chunk_cap, t.nbytes - done)
                view = memoryview(self._mm)[t.offset + done : t.offset + done + want]
                raw = bytes(view)
                if not self.lib.yg_write(self.gpu, buf, done, raw, want):
                    raise RuntimeError(f"yg_write failed for DFlash2 tensor {name}")
                done += want
            self._w[name] = buf
            total += t.nbytes
        if not self.lib.yg_wait(self.gpu):
            raise RuntimeError("yg_wait failed after DFlash2 upload")
        self.loaded_bytes = total

    def _alloc_scratch_and_kv(self) -> None:
        B = self.block_size
        R = B - 1
        M = self.max_ctx_batch
        D = self.hidden
        self._ids = self._alloc(B * 4)
        self._cx = self._alloc(M * D * 4)
        self._cn = self._alloc(M * D * 4)
        self._ck = self._alloc(M * self.kv_dim * 4)
        self._cv = self._alloc(M * self.kv_dim * 4)

        self._h = self._alloc(B * D * 4)
        self._n = self._alloc(B * D * 4)
        self._a = self._alloc(B * D * 4)
        self._t = self._alloc(B * D * 4)
        self._kp = self._alloc(B * 4 * self.conv_groups * 4)
        self._qb = self._alloc(B * self.q_dim * 4)
        self._kb = self._alloc(B * self.kv_dim * 4)
        self._vb = self._alloc(B * self.kv_dim * 4)
        self._att = self._alloc(B * self.q_dim * 4)
        self._mlp_act = self._alloc(B * self.inter * 4)
        self._fin = self._alloc(R * D * 4)
        self._logits = self._alloc(R * self.vocab * 4)
        self._top_sc = self._alloc(R * _TOPK_SPLITS * 2 * self.selector_top_k * 4)
        self._top_out = self._alloc(R * 2 * self.selector_top_k * 4)
        self._hg_out = self._alloc(R * self.selector_rank * 4)

        kv_bytes = self.kv_heads * self.sliding_window * self.head_dim * 2
        self._k_caches = [self._alloc(kv_bytes) for _ in range(self.layers)]
        self._v_caches = [self._alloc(kv_bytes) for _ in range(self.layers)]

    def _bind(self, pipe_name: str, bufs: list[int | tuple[int, int, int]]) -> int:
        key_entries: list[tuple[int, int, int]] = []
        flat: list[int] = []
        for item in bufs:
            if isinstance(item, tuple):
                b, off, ln = item
            else:
                b, off, ln = item, 0, self._buf_sizes[item]
            key_entries.append((b, off, ln))
            flat.extend((b, off, ln))
        key = (pipe_name, tuple(key_entries))
        bid = self._bind_cache.get(key)
        if bid is None:
            arr = (ctypes.c_uint32 * len(flat))(*flat)
            bid = int(self.lib.yg_bind(self.gpu, self._pipes[pipe_name], arr, len(key_entries)))
            if not bid:
                raise RuntimeError(f"yg_bind failed for DFlash2 {pipe_name}")
            self._bind_cache[key] = bid
        return bid

    def _emit(
        self,
        cmds: list[list[int]],
        pipe_name: str,
        bufs: list[int | tuple[int, int, int]],
        grid: tuple[int, int, int],
        push: list[int],
    ) -> None:
        bid = self._bind(pipe_name, bufs)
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
        cmds.append([_YG_CMD_DISPATCH, bid, int(grid[0]), int(grid[1]), int(grid[2]), 0])

    def _run_cmds(self, cmds: list[list[int]]) -> float:
        cmd_arr = np.asarray(cmds, dtype=np.uint32)
        gpu_ms = ctypes.c_double(0.0)
        t0 = time.perf_counter()
        ok = self.lib.yg_execute(
            self.gpu,
            cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            len(cmds),
            0,
            ctypes.byref(gpu_ms),
        )
        if not ok or not self.lib.yg_wait(self.gpu):
            raise RuntimeError("DFlash2 yg_execute failed")
        return (time.perf_counter() - t0) * 1000.0

    def _triplet(self, prefix: str) -> list[int]:
        return [
            self._w[f"{prefix}.weight"],
            self._w[f"{prefix}.weight_scale"],
            self._w[f"{prefix}.weight_scale_2"],
        ]

    def reset(self) -> None:
        zero = bytes(4 << 20)
        for buf in (*self._k_caches, *self._v_caches):
            size = self._buf_sizes[buf]
            done = 0
            while done < size:
                want = min(len(zero), size - done)
                self.lib.yg_write(self.gpu, buf, done, zero, want)
                done += want
        self.lib.yg_wait(self.gpu)

    def commit_context(self, count: int, pos0: int) -> float:
        """Project `count` tapped target rows from `dflash_feat` into drafter KV caches."""
        if count <= 0:
            return 0.0
        D = self.hidden
        feat_dim = len(self.target_layer_ids) * D
        cmds: list[list[int]] = []

        # 1. fc: [count, 5*D] -> [count, D]
        fc_t = self._triplet("fc")
        if count == 1:
            self._emit(
                cmds,
                "muse_matvec_nvfp4",
                [*fc_t, self._feat_buf, self._cx],
                (_ceildiv(D, 4), 1, 1),
                [D, feat_dim, 1, D],
            )
        else:
            pipe = self._gemm_b8_pipe if count <= 8 else self._gemm_pipe
            t_div = 8 if (self.use_tensor_gemm and count <= 8) else 16
            self._emit(
                cmds,
                pipe,
                [*fc_t, self._feat_buf, self._cx],
                (_ceildiv(D, 64), _ceildiv(count, t_div), 1),
                [D, feat_dim, count, D],
            )

        # 2. hidden_norm (standard BF16 RMSNorm, weightOffset=0.0)
        self._emit(
            cmds,
            "df_rms_norm_bf16",
            [self._cx, self._w["hidden_norm.weight"], self._cn],
            (count, 1, 1),
            [D, count, _f32_bits(self.eps), _f32_bits(0.0)],
        )

        # 3. Project K & V into each drafter layer's sliding-window KV cache
        for i in range(self.layers):
            lp = f"layers.{i}"
            k_t = self._triplet(f"{lp}.self_attn.k_proj")
            v_t = self._triplet(f"{lp}.self_attn.v_proj")
            if count == 1:
                self._emit(
                    cmds, "muse_matvec_nvfp4", [*k_t, self._cn, self._ck],
                    (_ceildiv(self.kv_dim, 4), 1, 1), [self.kv_dim, D, 1, self.kv_dim],
                )
                self._emit(
                    cmds, "muse_matvec_nvfp4", [*v_t, self._cn, self._cv],
                    (_ceildiv(self.kv_dim, 4), 1, 1), [self.kv_dim, D, 1, self.kv_dim],
                )
            else:
                pipe = self._gemm_b8_pipe if count <= 8 else self._gemm_pipe
                t_div = 8 if (self.use_tensor_gemm and count <= 8) else 16
                self._emit(
                    cmds, pipe, [*k_t, self._cn, self._ck],
                    (_ceildiv(self.kv_dim, 64), _ceildiv(count, t_div), 1), [self.kv_dim, D, count, self.kv_dim],
                )
                self._emit(
                    cmds, pipe, [*v_t, self._cn, self._cv],
                    (_ceildiv(self.kv_dim, 64), _ceildiv(count, t_div), 1), [self.kv_dim, D, count, self.kv_dim],
                )
            self._emit(
                cmds,
                "df_head_norm_rope_bf16",
                [self._ck, self._w[f"{lp}.self_attn.k_norm.weight"]],
                (self.kv_heads, count, 1),
                [self.kv_heads, self.head_dim, count, pos0, _f32_bits(self.eps), _f32_bits(self.rope_theta), _f32_bits(0.0), 0],
            )
            self._emit(
                cmds,
                "df_kv_store_f16",
                [self._ck, self._cv, self._k_caches[i], self._v_caches[i]],
                (_ceildiv(count * self.kv_dim, 256), 1, 1),
                [count, self.kv_heads, self.head_dim, self.sliding_window, pos0, 0, 0, 0],
            )

        return self._run_cmds(cmds)

    def draft(self, verified_token: int, pos: int, k: int | None = None) -> tuple[list[int], float]:
        """Draft `R = min(k, block_size - 1)` speculative tokens after `verified_token` at `pos`."""
        R = min(int(k or (self.block_size - 1)), self.block_size - 1)
        Bf = (R + 1) if self.causal else self.block_size
        D = self.hidden

        # Write [verified_token, mask, mask, ...] into self._ids
        ids = [int(verified_token)] + [self.mask_token_id] * (Bf - 1)
        raw_ids = struct.pack(f"<{Bf}I", *ids)
        if not self.lib.yg_write(self.gpu, self._ids, 0, raw_ids, len(raw_ids)):
            raise RuntimeError("DFlash2 yg_write ids failed")

        cmds: list[list[int]] = []
        # 1. Embed via target's shared NVFP4 embed_tokens (raw unnormalized, eps=-1.0)
        self._emit(
            cmds,
            "muse_embed_nvfp4",
            [self._ids, *self._embed_triplet, self._h],
            (Bf, 1, 1),
            [D, Bf, _f32_bits(-1.0), 0],
        )

        conv_wg = _ceildiv(Bf * D, 256)
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        # 2. 5 DFlash-2 transformer layers with 2-tap dynamic convolutions
        for i in range(self.layers):
            lp = f"layers.{i}"
            # Attention sublayer
            self._emit(
                cmds, "df_rms_norm_bf16", [self._h, self._w[f"{lp}.input_layernorm.weight"], self._n],
                (Bf, 1, 1), [D, Bf, _f32_bits(self.eps), _f32_bits(0.0)],
            )
            self._emit(
                cmds, self._bf16_pipe,
                [self._w[f"{lp}.attention_conv.kernel_projection.weight"], self._n, self._kp],
                (_ceildiv(4 * self.conv_groups, self._bf16_tile_m), _ceildiv(Bf, 16), 1),
                [4 * self.conv_groups, D, Bf, 4 * self.conv_groups],
            )
            self._emit(
                cmds, "df_conv_bf16",
                [self._n, self._kp, self._w[f"{lp}.attention_conv.base_kernel"], self._a],
                (conv_wg, 1, 1),
                [Bf, D, self.conv_group_size, 0, 0, self.conv_groups, 0, 0],
            )
            for proj, dst, rows in (
                ("q_proj", self._qb, self.q_dim),
                ("k_proj", self._kb, self.kv_dim),
                ("v_proj", self._vb, self.kv_dim),
            ):
                self._emit(
                    cmds, self._gemm_pipe,
                    [*self._triplet(f"{lp}.self_attn.{proj}"), self._a, dst],
                    (_ceildiv(rows, 64), _ceildiv(Bf, 16), 1),
                    [rows, D, Bf, rows],
                )
            self._emit(
                cmds, "df_head_norm_rope_bf16",
                [self._qb, self._w[f"{lp}.self_attn.q_norm.weight"]],
                (self.heads, Bf, 1),
                [self.heads, self.head_dim, Bf, pos, _f32_bits(self.eps), _f32_bits(self.rope_theta), _f32_bits(0.0), 0],
            )
            self._emit(
                cmds, "df_head_norm_rope_bf16",
                [self._kb, self._w[f"{lp}.self_attn.k_norm.weight"]],
                (self.kv_heads, Bf, 1),
                [self.kv_heads, self.head_dim, Bf, pos, _f32_bits(self.eps), _f32_bits(self.rope_theta), _f32_bits(0.0), 0],
            )
            self._emit(
                cmds, "df_kv_store_f16",
                [self._kb, self._vb, self._k_caches[i], self._v_caches[i]],
                (_ceildiv(Bf * self.kv_dim, 256), 1, 1),
                [Bf, self.kv_heads, self.head_dim, self.sliding_window, pos, 0, 0, 0],
            )
            self._emit(
                cmds, "df_attn_f16",
                [self._qb, self._k_caches[i], self._v_caches[i], self._att],
                (self.heads, Bf, 1),
                [Bf, self.heads, self.kv_heads, self.head_dim, self.sliding_window, pos, 1 if self.causal else 0, _f32_bits(attn_scale)],
            )
            self._emit(
                cmds, self._gemm_pipe,
                [*self._triplet(f"{lp}.self_attn.o_proj"), self._att, self._t],
                (_ceildiv(D, 64), _ceildiv(Bf, 16), 1),
                [D, self.q_dim, Bf, D],
            )
            self._emit(
                cmds, "df_conv_bf16",
                [self._t, self._kp, self._w[f"{lp}.attention_conv.base_kernel"], self._a],
                (conv_wg, 1, 1),
                [Bf, D, self.conv_group_size, 2 * self.conv_groups, 2 * D, self.conv_groups, 0, 0],
            )
            self._emit(cmds, "df_add", [self._h, self._a], (conv_wg, 1, 1), [Bf * D, 0, 0, 0])

            # MLP sublayer
            self._emit(
                cmds, "df_rms_norm_bf16", [self._h, self._w[f"{lp}.post_attention_layernorm.weight"], self._n],
                (Bf, 1, 1), [D, Bf, _f32_bits(self.eps), _f32_bits(0.0)],
            )
            self._emit(
                cmds, self._bf16_pipe,
                [self._w[f"{lp}.mlp_conv.kernel_projection.weight"], self._n, self._kp],
                (_ceildiv(4 * self.conv_groups, self._bf16_tile_m), _ceildiv(Bf, 16), 1),
                [4 * self.conv_groups, D, Bf, 4 * self.conv_groups],
            )
            self._emit(
                cmds, "df_conv_bf16",
                [self._n, self._kp, self._w[f"{lp}.mlp_conv.base_kernel"], self._a],
                (conv_wg, 1, 1),
                [Bf, D, self.conv_group_size, 0, 0, self.conv_groups, 0, 0],
            )
            self._emit(
                cmds, self._mlp_pipe,
                [*self._triplet(f"{lp}.mlp.gate_proj"), *self._triplet(f"{lp}.mlp.up_proj"), self._a, self._mlp_act],
                (_ceildiv(self.inter, self._mlp_tile_m), _ceildiv(Bf, 16), 1),
                [self.inter, D, Bf, self.inter],
            )
            self._emit(
                cmds, self._gemm_pipe,
                [*self._triplet(f"{lp}.mlp.down_proj"), self._mlp_act, self._t],
                (_ceildiv(D, 64), _ceildiv(Bf, 16), 1),
                [D, self.inter, Bf, D],
            )
            self._emit(
                cmds, "df_conv_bf16",
                [self._t, self._kp, self._w[f"{lp}.mlp_conv.base_kernel"], self._a],
                (conv_wg, 1, 1),
                [Bf, D, self.conv_group_size, 2 * self.conv_groups, 2 * D, self.conv_groups, 0, 0],
            )
            self._emit(cmds, "df_add", [self._h, self._a], (conv_wg, 1, 1), [Bf * D, 0, 0, 0])

        # 3. Final norm on R mask rows (starting at row 1, byte offset D * 4)
        self._emit(
            cmds,
            "df_rms_norm_bf16",
            [(self._h, D * 4, R * D * 4), self._w["norm.weight"], self._fin],
            (R, 1, 1),
            [D, R, _f32_bits(self.eps), _f32_bits(0.0)],
        )

        # 4. Project R mask rows through target's shared NVFP4 lm_head
        lm_pipe = self._gemm_b8_pipe if R <= 8 else self._gemm_pipe
        lm_tdiv = 8 if (self.use_tensor_gemm and R <= 8) else 16
        self._emit(
            cmds,
            lm_pipe,
            [*self._lm_head_triplet, self._fin, self._logits],
            (_ceildiv(self.vocab, 64), _ceildiv(R, lm_tdiv), 1),
            [self.vocab, D, R, self.vocab],
        )
        if self.apply_output_multiplier:
            out_mul = float(self.target.cfg.get("output_multiplier", 1.0))
            softcap = float(self.target.cfg.get("final_logit_softcapping", 20.0))
            self._emit(
                cmds,
                "muse_logit_scale_softcap",
                [self._logits],
                (_ceildiv(R * self.vocab, 128), 1, 1),
                [R * self.vocab, _f32_bits(out_mul), _f32_bits(softcap), 0],
            )

        # 5. Two-pass Top-K candidates + selector hidden projection
        self._emit(
            cmds, "df_topk_pass1", [self._logits, self._top_sc],
            (R, _TOPK_SPLITS, 1), [self.vocab, self.selector_top_k, _TOPK_SPLITS, 0],
        )
        self._emit(
            cmds, "df_topk_pass2", [self._top_sc, self._top_out],
            (R, 1, 1), [self.vocab, self.selector_top_k, _TOPK_SPLITS, 0],
        )
        self._emit(
            cmds, self._bf16_pipe,
            [self._w["candidate_selector.hidden_projection.weight"], self._fin, self._hg_out],
            (_ceildiv(self.selector_rank, self._bf16_tile_m), _ceildiv(R, 16), 1),
            [self.selector_rank, D, R, self.selector_rank],
        )

        gpu_ms = self._run_cmds(cmds)

        # 6. Tiny readback (top_out + hg_out) & pairwise codebook path selector
        top_raw = np.empty(R * 2 * self.selector_top_k, dtype=np.float32)
        hg_arr = np.empty((R, self.selector_rank), dtype=np.float32)
        if not self.lib.yg_map(self.gpu, self._top_out, top_raw.ctypes.data_as(ctypes.c_void_p), top_raw.nbytes):
            raise RuntimeError("DFlash2 yg_map top_out failed")
        if not self.lib.yg_map(self.gpu, self._hg_out, hg_arr.ctypes.data_as(ctypes.c_void_p), hg_arr.nbytes):
            raise RuntimeError("DFlash2 yg_map hg_out failed")

        top_u = top_raw.view(np.uint32).reshape(R, 2 * self.selector_top_k)
        top_f = top_raw.reshape(R, 2 * self.selector_top_k)
        K = self.selector_top_k

        drafts: list[int] = []
        prev = int(verified_token)
        for t in range(R):
            cand_ids = top_u[t, K:]
            cand_vals = top_f[t, :K]
            valid = cand_ids < self.vocab
            if not np.any(valid):
                drafts.append(0)
                prev = 0
                continue
            v_ids = cand_ids[valid]
            v_vals = cand_vals[valid]
            a_vec = _bf16_u16_to_f32(self._pred_cb[prev]) * hg_arr[t]
            b_mat = _bf16_u16_to_f32(self._succ_cb[v_ids])
            scores = v_vals + (b_mat @ a_vec)
            best_id = int(v_ids[int(np.argmax(scores))])
            drafts.append(best_id)
            prev = best_id

        return drafts, gpu_ms

    def close(self) -> None:
        self._pred_cb = None
        self._succ_cb = None
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
            self._mm = None
        if hasattr(self, "_mm_file") and self._mm_file is not None:
            self._mm_file.close()
            self._mm_file = None


def _has_repetition_loop(tokens: list[int]) -> bool:
    """Detect unambiguous degenerate repetition loops (never triggers on normal code/prose)."""
    n = len(tokens)
    if n >= 32 and len(set(tokens[-32:])) == 1:
        return True
    # Check verbatim repeating periods of length 2..64 repeated 6+ times consecutively
    if n >= 48:
        max_p = min(64, n // 6)
        for p in range(2, max_p + 1):
            reps = 6 if p <= 16 else 4
            if n < p * reps:
                continue
            unit = tokens[-p:]
            if all(tokens[n - (k + 1) * p : n - k * p] == unit for k in range(1, reps)):
                return True
    return False


def run_local_session_generate(
    engine: Any,
    drafter: MuseDFlash2Drafter | None,
    tokenizer: Any,
    prompt: str | None = None,
    *,
    messages: list[dict[str, Any]] | None = None,
    system: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.95,
    adaptive: bool = True,
    on_text: Any = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """Generate on an already-loaded local `MuseGlimmerStageEngine` (+ optional `MuseDFlash2Drafter`)."""
    stops = {
        tok_id
        for s in ("<|end_of_text|>", "<|eot|>", "<|eom|>", "<|start|>")
        if (tok_id := tokenizer.token_to_id(s)) is not None
    }
    stops.add(200001)

    def _msg_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                str(p.get("text", ""))
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        return ""

    parts = ["<|begin_of_text|>"]
    if messages:
        for m in messages:
            role = m.get("role", "user")
            content = _msg_text(m.get("content", ""))
            if role == "system":
                parts.append(f"<|start|>system<|message|>{content}<|eot|>")
            elif role == "assistant":
                parts.append(f"<|start|>assistant to=user<|message|>{content}<|eot|>")
            else:
                parts.append(f"<|start|>user<|message|>{content}<|eot|>")
        parts.append("<|start|>assistant to=user<|message|>")
    else:
        if system:
            parts.append(f"<|start|>system<|message|>{system}<|eot|>")
        parts.append(f"<|start|>user<|message|>{prompt or ''}<|eot|><|start|>assistant to=user<|message|>")
    ids = tokenizer.encode("".join(parts), add_special_tokens=False).ids

    engine.reset()
    if drafter is not None:
        drafter.reset()

    t_pre = time.perf_counter()
    pos = 0
    prefix = ids[:-1]
    while pos < len(prefix):
        if cancel_event is not None and cancel_event.is_set():
            break
        rem = len(prefix) - pos
        chunk = next((b for b in (32, 16, 8, 4, 1) if b <= rem), 1)
        engine.step(pos, struct.pack(f"<{chunk}I", *prefix[pos : pos + chunk]), seq_len=chunk, include_head=False)
        if drafter is not None:
            drafter.commit_context(chunk, pos)
        pos += chunk

    out, _ = engine.step(
        len(ids) - 1,
        struct.pack("<I", ids[-1]),
        seq_len=1,
        include_head=True,
        temperature=temperature,
        top_p=top_p,
    )
    if drafter is not None:
        drafter.commit_context(1, len(ids) - 1)
    prefill_s = time.perf_counter() - t_pre

    cur_tok = struct.unpack("<I", out)[0]
    pos = len(ids)
    generated: list[int] = []
    emitted_len = 0

    def _emit_delta(final: bool = False) -> None:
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
        _emit_delta()

    t_dec = time.perf_counter()
    use_spec = drafter is not None and temperature <= 0.0
    ctx_limit = int(getattr(engine, "context", 0) or 0)
    if ctx_limit > 0:
        margin = drafter.block_size if use_spec and drafter is not None else 1
        max_tokens = min(max_tokens, max(0, ctx_limit - len(ids) - margin))
    stopped_reason = "stop"
    if not use_spec:
        while len(generated) < max_tokens and cur_tok not in stops:
            if cancel_event is not None and cancel_event.is_set():
                break
            out, _ = engine.step(
                pos,
                struct.pack("<I", cur_tok),
                seq_len=1,
                include_head=True,
                temperature=temperature,
                top_p=top_p,
            )
            nxt = struct.unpack("<I", out)[0]
            if nxt in stops:
                break
            generated.append(nxt)
            _emit_delta()
            if _has_repetition_loop(generated):
                break
            pos += 1
            cur_tok = nxt
    else:
        assert drafter is not None
        block_size = drafter.block_size
        ema_accept = 3.0
        b1_cooldown = 0
        while len(generated) < max_tokens and cur_tok not in stops:
            if cancel_event is not None and cancel_event.is_set():
                break
            if adaptive and b1_cooldown > 0:
                out, _ = engine.step(pos, struct.pack("<I", cur_tok), seq_len=1, include_head=True)
                drafter.commit_context(1, pos)
                b1_cooldown -= 1
                nxt = struct.unpack("<I", out)[0]
                if nxt in stops:
                    break
                generated.append(nxt)
                _emit_delta()
                if _has_repetition_loop(generated):
                    break
                pos += 1
                cur_tok = nxt
                continue

            cur_b = block_size if (not adaptive or ema_accept >= 3.5) else (8 if 8 in engine._verify_progs else block_size)
            drafts, _ = drafter.draft(cur_tok, pos, k=cur_b - 1)
            preds, _ = engine.verify_block(pos, [cur_tok, *drafts])
            n_accept = 0
            while n_accept < len(drafts) and drafts[n_accept] == preds[n_accept]:
                n_accept += 1
            ema_accept = 0.6 * ema_accept + 0.4 * float(n_accept)
            if adaptive and ema_accept < 1.25:
                b1_cooldown = 4
            drafter.commit_context(1 + n_accept, pos)
            hit_stop = False
            for t in (*drafts[:n_accept], preds[n_accept]):
                if t in stops:
                    hit_stop = True
                    break
                generated.append(t)
                if len(generated) >= max_tokens:
                    break
            _emit_delta()
            if hit_stop or _has_repetition_loop(generated):
                break
            pos += 1 + n_accept
            cur_tok = preds[n_accept]

    if len(generated) >= max_tokens and cur_tok not in stops:
        stopped_reason = "length"
    _emit_delta(final=True)
    decode_s = time.perf_counter() - t_dec
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=False),
        "prompt_tokens": len(ids),
        "generated_tokens": len(generated),
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "finish_reason": stopped_reason,
    }


def speculative_generate_m5(
    model_dir: str | Path,
    drafter_dir: str | Path,
    prompt: str,
    *,
    max_tokens: int = 128,
    context: int = 8192,
    apply_output_multiplier: bool = False,
    use_tensor_gemm: bool = True,
    adaptive: bool = True,
) -> dict[str, Any]:
    """Run Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 speculative decoding on single-worker Metal."""
    from tokenizers import Tokenizer
    from ygaraty.backends.native.muse_glimmer_runner import MuseGlimmerStageEngine

    ckpt = read_safetensors_dir(drafter_dir)
    dc = ckpt.config["dflash_config"]
    tap_layers = tuple(int(x) for x in dc["target_layer_ids"])
    block_size = int(dc.get("block_size", 16))
    verify_sizes = (8, block_size) if (adaptive and block_size > 8) else (block_size,)

    engine = MuseGlimmerStageEngine(
        model_dir,
        first=0,
        last=52,
        backend="metal",
        context=context,
        use_tensor_gemm=use_tensor_gemm,
        dflash_tap_layers=tap_layers,
        verify_batches=verify_sizes,
    )
    drafter = MuseDFlash2Drafter(
        drafter_dir,
        engine,
        apply_output_multiplier=apply_output_multiplier,
        use_tensor_gemm=use_tensor_gemm,
    )
    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    stops = {
        tok_id
        for s in ("<|end_of_text|>", "<|eot|>")
        if (tok_id := tok.token_to_id(s)) is not None
    }
    stops.add(200001)

    formatted = f"<|begin_of_text|><|start|>user<|message|>{prompt}<|eot|><|start|>assistant to=user<|message|>"
    ids = tok.encode(formatted, add_special_tokens=False).ids

    engine.reset()
    drafter.reset()

    # 1. Prefill prompt + commit tapped target hidden states into drafter KV cache
    t_pre = time.perf_counter()
    pos = 0
    prefix = ids[:-1]
    while pos < len(prefix):
        rem = len(prefix) - pos
        chunk = next((b for b in (32, 16, 8, 4, 1) if b <= rem), 1)
        engine.step(pos, struct.pack(f"<{chunk}I", *prefix[pos : pos + chunk]), seq_len=chunk, include_head=False)
        drafter.commit_context(chunk, pos)
        pos += chunk

    out, _ = engine.step(len(ids) - 1, struct.pack("<I", ids[-1]), seq_len=1, include_head=True)
    drafter.commit_context(1, len(ids) - 1)
    prefill_s = time.perf_counter() - t_pre

    cur_tok = struct.unpack("<I", out)[0]
    pos = len(ids)
    generated: list[int] = []
    if cur_tok not in stops:
        generated.append(cur_tok)

    # 2. Adaptive speculative decode loop (B=1 / B=8 / B=16 based on acceptance EMA)
    t_dec = time.perf_counter()
    verify_calls = 0
    b1_calls = 0
    b_counts = {1: 0, 8: 0, 16: 0}
    total_accepted = 0
    draft_ms_tot = 0.0
    verify_ms_tot = 0.0
    commit_ms_tot = 0.0
    ema_accept = 3.0  # start at B=8; quickly ramps to B=16 on coding or B=1 on terse prose
    b1_cooldown = 0

    while len(generated) < max_tokens and cur_tok not in stops:
        if adaptive and b1_cooldown > 0:
            # Fast B=1 bypass during low-acceptance stretches
            out, v_ms = engine.step(pos, struct.pack("<I", cur_tok), seq_len=1, include_head=True)
            c_ms = drafter.commit_context(1, pos)
            b1_calls += 1
            b_counts[1] += 1
            verify_ms_tot += v_ms
            commit_ms_tot += c_ms
            b1_cooldown -= 1
            nxt = struct.unpack("<I", out)[0]
            if nxt in stops:
                break
            generated.append(nxt)
            pos += 1
            cur_tok = nxt
            continue

        if not adaptive or ema_accept >= 3.5:
            cur_b = block_size
        else:
            cur_b = 8 if 8 in verify_sizes else block_size

        drafts, d_ms = drafter.draft(cur_tok, pos, k=cur_b - 1)
        draft_ms_tot += d_ms
        verify_ids = [cur_tok, *drafts]
        preds, v_ms = engine.verify_block(pos, verify_ids)
        verify_ms_tot += v_ms
        verify_calls += 1
        b_counts[cur_b] = b_counts.get(cur_b, 0) + 1

        n_accept = 0
        while n_accept < len(drafts) and drafts[n_accept] == preds[n_accept]:
            n_accept += 1
        total_accepted += n_accept
        ema_accept = 0.6 * ema_accept + 0.4 * float(n_accept)
        if adaptive and ema_accept < 1.25:
            b1_cooldown = 4

        # Commit 1 (cur_tok) + n_accept accepted draft tokens into drafter KV cache
        c_ms = drafter.commit_context(1 + n_accept, pos)
        commit_ms_tot += c_ms

        emitted = [*drafts[:n_accept], preds[n_accept]]
        hit_stop = False
        for t in emitted:
            if t in stops:
                hit_stop = True
                break
            generated.append(t)
            if len(generated) >= max_tokens:
                break
        if hit_stop:
            break
        pos += 1 + n_accept
        cur_tok = preds[n_accept]

    decode_s = time.perf_counter() - t_dec
    text = tok.decode(generated, skip_special_tokens=False)
    drafter.close()
    engine.close()

    total_steps = verify_calls + b1_calls
    return {
        "text": text,
        "prompt_tokens": len(ids),
        "generated_tokens": len(generated),
        "prefill_s": prefill_s,
        "prefill_tps": len(ids) / max(prefill_s, 1e-6),
        "decode_s": decode_s,
        "decode_tps": max(0, len(generated) - 1) / max(decode_s, 1e-6) if len(generated) > 1 else 0.0,
        "verify_calls": verify_calls,
        "b_counts": b_counts,
        "mean_accepted_per_step": (total_accepted / verify_calls) if verify_calls else 0.0,
        "mean_tokens_per_step": ((total_accepted + total_steps) / total_steps) if total_steps else 0.0,
        "avg_draft_ms": draft_ms_tot / max(1, verify_calls),
        "avg_verify_ms": verify_ms_tot / max(1, total_steps),
        "avg_commit_ms": commit_ms_tot / max(1, total_steps),
    }
