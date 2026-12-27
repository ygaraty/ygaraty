"""Native Apple Metal GPU Vision Encoder powered by StageImageV2 (`qwen_vision.metal`).

Compiles `packed_metal.m` into a cached shared library (`libygaraty_packed_metal.dylib`),
loads `mmproj-*.gguf` BF16/F32 weights directly into Metal VRAM via `yg_*`, and executes
the full Qwen2.5-VL / Qwen3.5 / Qwen4 ViT + spatial merger in one `MTLCommandBuffer`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import threading
from pathlib import Path

import numpy as np

from .image import decode_image_source, extract_qwen_patches
from .mmproj import MmprojConfig, inspect_mmproj_gguf


_YG_CMD_DISPATCH = 0
_YG_CMD_PUSH_4 = 4
_BUILD_LOCK = threading.Lock()
_CACHED_LIB: ctypes.CDLL | None = None


def _packed_metal_source() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "backends"
        / "native"
        / "agent"
        / "packed_metal.m"
    )


def _dylib_cache_path(src: Path) -> Path:
    h = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "ygaraty" / "native" / f"vision-metal-{h}" / "libygaraty_packed_metal.dylib"


def load_packed_metal_lib() -> ctypes.CDLL:
    """Compile (once) and load `libygaraty_packed_metal.dylib` for direct Metal execution."""
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    if platform.system() != "Darwin":
        raise RuntimeError("NativeMetalVisionEncoder is only supported on macOS Apple Silicon")
    with _BUILD_LOCK:
        if _CACHED_LIB is not None:
            return _CACHED_LIB
        src = _packed_metal_source()
        dylib = _dylib_cache_path(src)
        if not dylib.is_file():
            dylib.parent.mkdir(parents=True, exist_ok=True)
            tmp = dylib.with_suffix(".tmp.dylib")
            cmd = [
                "clang",
                "-O2",
                "-shared",
                "-fPIC",
                "-fobjc-arc",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                str(src),
                "-o",
                str(tmp),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to build libygaraty_packed_metal.dylib: {res.stderr.strip()}"
                )
            tmp.replace(dylib)

        lib = ctypes.CDLL(str(dylib))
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
        lib.metal_pipeline.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.metal_pipeline.restype = ctypes.c_uint32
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

        lib.yg_execute_profiled.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.yg_execute_profiled.restype = ctypes.c_int
        if hasattr(lib, "metal_flush_archive"):
            lib.metal_flush_archive.argtypes = [ctypes.c_void_p]
            lib.metal_flush_archive.restype = None
        _CACHED_LIB = lib
        return lib


class NativeMetalVisionEncoder:
    """Drop-in Metal GPU replacement for `QwenVisionEncoder` executing `StageImageV2`."""

    def __init__(self, mmproj_path: str | Path, *, max_patches: int = 2304):
        from ygaraty.models.qwen.qwen_vision_tape import compile_qwen_vision_stage

        self.path = Path(mmproj_path).expanduser().resolve()
        info = inspect_mmproj_gguf(self.path)
        self.cfg: MmprojConfig = info["config"]
        self.max_patches = int(max_patches)
        self.stage = compile_qwen_vision_stage(
            self.path, target="metal", max_patches=self.max_patches
        )
        self._lib = load_packed_metal_lib()
        self._ctx = self._lib.yg_open()
        if not self._ctx:
            raise RuntimeError("Failed to open Metal GPU device for vision encoder")
        self._lock = threading.Lock()
        self._buffers: list[int] = []
        self._pipelines: list[int] = []
        self._bindings: list[int] = []
        self._closed = False
        try:
            self._load_stage()
        except Exception:
            self.close()
            raise

    def _load_stage(self) -> None:
        lib, ctx = self._lib, self._ctx
        # 1. Allocate buffers and stream GGUF weight slices directly into Metal VRAM.
        with self.path.open("rb") as fh:
            for b in self.stage["buffers"]:
                size = int(b["size"])
                usage = int(b.get("usage", 140))
                bid = int(lib.yg_buffer(ctx, size, usage))
                if not bid:
                    raise RuntimeError(f"Failed to allocate Metal buffer ({size} bytes)")
                self._buffers.append(bid)
                gguf = b.get("gguf")
                if gguf is not None:
                    fh.seek(int(gguf["offset"]))
                    raw = fh.read(int(gguf["length"]))
                    if len(raw) != int(gguf["length"]):
                        raise ValueError(f"Truncated mmproj tensor {gguf['tensor']!r}")
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    if not lib.yg_write(ctx, bid, 0, arr.ctypes.data, len(raw)):
                        raise RuntimeError(f"Failed to upload mmproj tensor {gguf['tensor']!r}")
        if not lib.yg_wait(ctx):
            raise RuntimeError("Metal upload wait failed")

        # 2. Compile Metal shaders.
        from ygaraty.compiler.kernel_registry import METAL_PACKED_DIR

        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        src_cache: dict[str, bytes] = {}
        for sh in self.stage["shaders"]:
            if "source" in sh:
                src = sh["source"].encode("utf-8")
            else:
                sf = str(sh["sourceFile"])
                if sf not in src_cache:
                    p = Path(sf)
                    if not p.is_file():
                        p = METAL_PACKED_DIR / sf
                    src_cache[sf] = p.read_bytes()
                src = src_cache[sf]
            entry = sh["entry"].encode("utf-8")
            tg = sh.get("threads") or [128, 1, 1]
            threads = (ctypes.c_uint32 * 3)(int(tg[0]), int(tg[1]), int(tg[2]))
            pid = int(lib.metal_pipeline(ctx, src, entry, threads, null_u32, 0, null_u32, 0))
            if not pid:
                raise RuntimeError(f"Failed to compile Metal vision shader {sh['entry']!r}")
            self._pipelines.append(pid)

        # 3. Create buffer bindings.
        for sh_idx, entries in self.stage["bindings"]:
            pid = self._pipelines[sh_idx]
            flat = []
            for j in range(0, len(entries), 3):
                flat.append(self._buffers[entries[j]])
                flat.append(int(entries[j + 1]))
                flat.append(int(entries[j + 2]))
            arr = (ctypes.c_uint32 * len(flat))(*flat)
            gid = int(lib.yg_bind(ctx, pid, arr, len(entries) // 3))
            if not gid:
                raise RuntimeError("Failed to bind Metal vision buffers")
            self._bindings.append(gid)

    def _build_commands(
        self, n_patches: int, grid_h: int, grid_w: int
    ) -> np.ndarray:
        cfg = self.cfg
        merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size
        n_merged = n_patches // merge_area
        runtime_vars = {
            "n_patches": int(n_patches),
            "n_merged": int(n_merged),
            "grid_h": int(grid_h),
            "grid_w": int(grid_w),
            "total_ffn": int(n_patches * cfg.intermediate_size),
            "total_merged": int(n_merged * merge_area * cfg.hidden_size),
        }
        cmds: list[list[int]] = []
        for batch in self.stage["programs"][0]:
            for op in batch["commands"]:
                if isinstance(op, list):
                    cmds.append([
                        _YG_CMD_DISPATCH,
                        self._bindings[op[0]],
                        int(op[1]),
                        int(op[2]),
                        int(op[3]),
                        0,
                    ])
                    continue
                push = list(op.get("push") or ())
                for pp in op.get("pushPatches") or ():
                    push[int(pp["word"])] = runtime_vars[pp["var"]]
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
                grid = [int(op["grid"][0]), int(op["grid"][1]), int(op["grid"][2])]
                for gp in op.get("gridPatches") or ():
                    val = runtime_vars[gp["var"]]
                    if "div" in gp:
                        d = int(gp["div"])
                        val = (val + d - 1) // d
                    grid[int(gp["axis"])] = val
                cmds.append([
                    _YG_CMD_DISPATCH,
                    self._bindings[int(op["binding"])],
                    grid[0],
                    grid[1],
                    grid[2],
                    0,
                ])
        return np.asarray(cmds, dtype=np.uint32)

    def encode_patches(
        self, patches: np.ndarray, grid_thw: tuple[int, int, int]
    ) -> np.ndarray:
        """Run ViT + spatial merger on Metal GPU -> `[N_merged, projection_dim]` float32."""
        if self._closed:
            raise RuntimeError("NativeMetalVisionEncoder is closed")
        cfg = self.cfg
        grid_t, grid_h, grid_w = grid_thw
        n_patches = int(patches.shape[0])
        if n_patches != grid_t * grid_h * grid_w:
            raise ValueError(f"Patch count {n_patches} does not match grid {grid_thw}")
        if n_patches > self.max_patches:
            raise ValueError(
                f"Image has {n_patches} patches, exceeding max_patches={self.max_patches}"
            )
        # Extract frame-0 patch features (3 * P * P) matching split v.patch_embd.weight/.1
        p_sz = cfg.patch_size
        t = cfg.temporal_patch_size
        f0 = np.ascontiguousarray(
            patches.reshape(n_patches, 3, t, p_sz, p_sz)[:, :, 0, :, :].reshape(
                n_patches, 3 * p_sz * p_sz
            ),
            dtype=np.float32,
        )
        merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size
        n_merged = n_patches // merge_area
        out = np.empty((n_merged, cfg.projection_dim), dtype=np.float32)

        cmds = self._build_commands(n_patches, grid_h, grid_w)
        in_buf = self._buffers[int(self.stage["input"])]
        out_buf = self._buffers[int(self.stage["output"])]
        ms = ctypes.c_double(0.0)

        with self._lock:
            if not self._lib.yg_write(self._ctx, in_buf, 0, f0.ctypes.data, f0.nbytes):
                raise RuntimeError("Failed to upload vision patches to Metal")
            if not self._lib.yg_execute(
                self._ctx,
                cmds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                int(cmds.shape[0]),
                1,
                ctypes.byref(ms),
            ):
                raise RuntimeError("Metal vision StageImageV2 execution failed")
            if not self._lib.yg_map(self._ctx, out_buf, out.ctypes.data, out.nbytes):
                raise RuntimeError("Failed to read back vision embeddings from Metal")
        return out

    def dispatch_kernel_names(self) -> list[str]:
        """Return the ordered kernel entry name for each dispatch/blit in the vision program."""
        shaders = self.stage["shaders"]
        bindings = self.stage["bindings"]
        names: list[str] = []
        for batch in self.stage["programs"][0]:
            for op in batch["commands"]:
                if isinstance(op, list):
                    names.append("blit_copy" if op[0] == 1 else "blit_zero")
                else:
                    sh_idx = int(bindings[int(op["binding"])][0])
                    names.append(str(shaders[sh_idx]["entry"]))
        return names

    def profile_patches(
        self,
        patches: np.ndarray,
        grid_thw: tuple[int, int, int],
        *,
        warmup: int = 1,
        iters: int = 3,
    ) -> dict:
        """Run batched timing + per-dispatch GPU profiling on Metal."""
        if self._closed:
            raise RuntimeError("NativeMetalVisionEncoder is closed")
        cfg = self.cfg
        grid_t, grid_h, grid_w = grid_thw
        n_patches = int(patches.shape[0])
        if n_patches != grid_t * grid_h * grid_w:
            raise ValueError(f"Patch count {n_patches} does not match grid {grid_thw}")
        if n_patches > self.max_patches:
            raise ValueError(
                f"Image has {n_patches} patches, exceeding max_patches={self.max_patches}"
            )
        p_sz = cfg.patch_size
        t = cfg.temporal_patch_size
        f0 = np.ascontiguousarray(
            patches.reshape(n_patches, 3, t, p_sz, p_sz)[:, :, 0, :, :].reshape(
                n_patches, 3 * p_sz * p_sz
            ),
            dtype=np.float32,
        )
        cmds = self._build_commands(n_patches, grid_h, grid_w)
        cmd_ptr = cmds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        n_cmds = int(cmds.shape[0])
        in_buf = self._buffers[int(self.stage["input"])]
        kernel_names = self.dispatch_kernel_names()
        n_disp = len(kernel_names)
        per_disp = np.zeros(n_disp, dtype=np.float64)
        out_count = ctypes.c_uint32(0)
        batched_ms: list[float] = []
        dispatch_samples: list[np.ndarray] = []

        with self._lock:
            if not self._lib.yg_write(self._ctx, in_buf, 0, f0.ctypes.data, f0.nbytes):
                raise RuntimeError("Failed to upload vision patches to Metal")
            ms = ctypes.c_double(0.0)
            for _ in range(max(0, warmup)):
                if not self._lib.yg_execute(self._ctx, cmd_ptr, n_cmds, 1, ctypes.byref(ms)):
                    raise RuntimeError("Metal vision warmup failed")
            for _ in range(max(1, iters)):
                if not self._lib.yg_execute(self._ctx, cmd_ptr, n_cmds, 1, ctypes.byref(ms)):
                    raise RuntimeError("Metal vision timed execution failed")
                batched_ms.append(float(ms.value))
            for _ in range(max(1, iters)):
                per_disp.fill(0.0)
                if not self._lib.yg_execute_profiled(
                    self._ctx,
                    cmd_ptr,
                    n_cmds,
                    per_disp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    n_disp,
                    ctypes.byref(out_count),
                ):
                    raise RuntimeError("Metal vision profiled execution failed")
                dispatch_samples.append(per_disp[: int(out_count.value)].copy())

        median_disp = np.median(np.stack(dispatch_samples, axis=0), axis=0)
        by_kernel: dict[str, list[float]] = {}
        for name, dt in zip(kernel_names, median_disp.tolist()):
            by_kernel.setdefault(name, []).append(float(dt))
        total_prof_ms = float(median_disp.sum())
        kernels = []
        for kname, dts in sorted(by_kernel.items(), key=lambda kv: sum(kv[1]), reverse=True):
            s = sum(dts)
            kernels.append({
                "kernel": kname,
                "calls": len(dts),
                "total_ms": round(s, 4),
                "avg_us": round((s / len(dts)) * 1000.0, 2),
                "pct": round((s / total_prof_ms * 100.0) if total_prof_ms > 0 else 0.0, 1),
            })
        return {
            "n_patches": n_patches,
            "n_tokens": n_patches // (cfg.spatial_merge_size * cfg.spatial_merge_size),
            "grid_thw": list(grid_thw),
            "batched_gpu_ms": round(float(np.median(batched_ms)), 3),
            "batched_gpu_min_ms": round(float(np.min(batched_ms)), 3),
            "profiled_sum_ms": round(total_prof_ms, 3),
            "dispatches": int(out_count.value),
            "kernels": kernels,
        }

    def encode_image(self, url_or_path: str) -> tuple[np.ndarray, tuple[int, int, int]]:
        """Decode, preprocess, and encode one image on Metal GPU."""
        cfg = self.cfg
        rgb = decode_image_source(url_or_path)
        patches, grid_thw = extract_qwen_patches(
            rgb,
            patch_size=cfg.patch_size,
            spatial_merge_size=cfg.spatial_merge_size,
            temporal_patch_size=cfg.temporal_patch_size,
            min_pixels=cfg.min_pixels,
            max_pixels=min(cfg.max_pixels, self.max_patches * cfg.patch_size * cfg.patch_size),
            image_mean=cfg.image_mean,
            image_std=cfg.image_std,
        )
        return self.encode_patches(patches, grid_thw), grid_thw

    def close(self) -> None:
        if not self._closed and self._ctx:
            self._lib.yg_close(self._ctx)
            self._ctx = None
            self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
