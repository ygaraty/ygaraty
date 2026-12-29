"""Hardware-timed Metal kernel profiler and environment metadata collector."""

from __future__ import annotations

import base64
import ctypes
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .fixtures import BenchFixture, KernelLaunchSpec, make_deterministic_png

_YG_CMD_DISPATCH = 0
_YG_CMD_PUSH_4 = 4


def _git_info() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    info: dict[str, Any] = {"sha": None, "branch": None, "dirty": None}
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short=10", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if sha.returncode == 0:
            info["sha"] = sha.stdout.strip()
        br = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if br.returncode == 0:
            info["branch"] = br.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if st.returncode == 0:
            info["dirty"] = bool(st.stdout.strip())
    except Exception:
        pass
    return info


def collect_environment(*, gpu_name: str | None = None) -> dict[str, Any]:
    """Capture reproducibility metadata (git SHA, host CPU/GPU/OS, Python, timestamp)."""
    chip = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            r = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                chip = r.stdout.strip()
        except Exception:
            pass
    ram_gib = None
    try:
        from ygaraty.backends.webgpu.diagnostics import _system_ram_gib

        ram_gib = _system_ram_gib()
    except Exception:
        pass
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "chip": chip,
        "gpu": gpu_name,
        "ram_gib": round(float(ram_gib), 1) if ram_gib else None,
        "python": platform.python_version(),
        "git": _git_info(),
    }


class MetalKernelProfiler:
    """Compiles and hardware-times individual Metal kernels via libygaraty_packed_metal.dylib."""

    def __init__(self) -> None:
        if sys.platform != "darwin":
            raise RuntimeError("MetalKernelProfiler requires macOS with Apple Metal")
        from ygaraty.backends.native.native_build import load_packed_metal_lib

        self._lib = load_packed_metal_lib()
        self._ctx = self._lib.yg_open()
        if not self._ctx:
            raise RuntimeError("Failed to initialize Metal device for profiling")
        self._closed = False
        name_buf = ctypes.create_string_buffer(256)
        self._lib.yg_name(self._ctx, name_buf)
        self.gpu_name = name_buf.value.decode("utf-8", errors="replace")

    def close(self) -> None:
        if not self._closed and self._ctx:
            self._lib.yg_close(self._ctx)
            self._ctx = None
            self._closed = True

    def __enter__(self) -> MetalKernelProfiler:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _compile_pipeline(self, spec: KernelLaunchSpec) -> int:
        from ygaraty.compiler.kernel_registry import METAL_PACKED_DIR

        src_path = Path(spec.metal_source)
        if not src_path.is_file():
            src_path = METAL_PACKED_DIR / spec.metal_source
        src_bytes = src_path.read_bytes()
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        threads = (ctypes.c_uint32 * 3)(*spec.threads)
        pid = int(
            self._lib.metal_pipeline(
                self._ctx,
                src_bytes,
                spec.entry.encode("utf-8"),
                threads,
                null_u32,
                0,
                null_u32,
                0,
            )
        )
        if not pid:
            raise RuntimeError(f"Failed to compile Metal kernel {spec.entry!r} from {src_path.name}")
        return pid

    def run_spec(
        self,
        spec: KernelLaunchSpec,
        *,
        name: str,
        warmup: int = 5,
        iters: int = 20,
    ) -> dict[str, Any]:
        """Execute one KernelLaunchSpec and return hardware GPU timing + roofline metrics."""
        if self._closed:
            raise RuntimeError("MetalKernelProfiler is closed")
        pid = self._compile_pipeline(spec)
        buf_ids: list[int] = []
        try:
            flat_triples: list[int] = []
            for arr in spec.buffers:
                contig = np.ascontiguousarray(arr)
                size = max(16, int(contig.nbytes))
                bid = int(self._lib.yg_buffer(self._ctx, size, 0))
                if not bid:
                    raise RuntimeError(f"Failed to allocate Metal buffer ({size} bytes)")
                buf_ids.append(bid)
                if not self._lib.yg_write(self._ctx, bid, 0, contig.ctypes.data, int(contig.nbytes)):
                    raise RuntimeError("Failed to upload fixture buffer to Metal")
                flat_triples.extend([bid, 0, size])
            if not self._lib.yg_wait(self._ctx):
                raise RuntimeError("Metal upload wait failed")

            triples_arr = (ctypes.c_uint32 * len(flat_triples))(*flat_triples)
            gid = int(self._lib.yg_bind(self._ctx, pid, triples_arr, len(spec.buffers)))
            if not gid:
                raise RuntimeError(f"Failed to bind Metal buffers for {spec.entry!r}")

            cmds: list[list[int]] = []
            pw = list(spec.push_words)
            for off in range(0, len(pw), 4):
                chunk = (pw[off : off + 4] + [0, 0, 0, 0])[:4]
                cmds.append([_YG_CMD_PUSH_4, off, chunk[0], chunk[1], chunk[2], chunk[3]])
            cmds.append([_YG_CMD_DISPATCH, gid, spec.grid[0], spec.grid[1], spec.grid[2], 0])
            cmd_arr = np.asarray(cmds, dtype=np.uint32)
            cmd_ptr = cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            n_cmds = int(cmd_arr.shape[0])

            ms = ctypes.c_double(0.0)
            for _ in range(max(1, warmup)):
                if not self._lib.yg_execute(self._ctx, cmd_ptr, n_cmds, 1, ctypes.byref(ms)):
                    raise RuntimeError(f"Metal warmup failed for {spec.entry!r}")

            # Auto-batch sub-2ms kernels inside one MTLCommandBuffer so dynamic GPU P-state
            # governors (e.g. Apple M5) run at steady-state clocks rather than idle clocks.
            batch_dispatches = 1
            if float(ms.value) < 2.0:
                batch_dispatches = min(32, max(4, int(4.0 / max(float(ms.value), 0.05))))
                batched_cmds = cmds * batch_dispatches
                cmd_arr = np.asarray(batched_cmds, dtype=np.uint32)
                cmd_ptr = cmd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                n_cmds = int(cmd_arr.shape[0])
                for _ in range(2):
                    if not self._lib.yg_execute(self._ctx, cmd_ptr, n_cmds, 1, ctypes.byref(ms)):
                        raise RuntimeError(f"Metal batched warmup failed for {spec.entry!r}")

            samples: list[float] = []
            for _ in range(max(1, iters)):
                if not self._lib.yg_execute(self._ctx, cmd_ptr, n_cmds, 1, ctypes.byref(ms)):
                    raise RuntimeError(f"Metal execution failed for {spec.entry!r}")
                samples.append(float(ms.value) / batch_dispatches)

            arr_ms = np.asarray(samples, dtype=np.float64)
            med_ms = float(np.median(arr_ms))
            min_ms = float(np.min(arr_ms))
            p95_ms = float(np.percentile(arr_ms, 95))
            gb_s = (spec.bytes_moved / 1e9) / (med_ms / 1e3) if med_ms > 0 else 0.0
            gflops = (spec.flops / 1e9) / (med_ms / 1e3) if med_ms > 0 else 0.0

            return {
                "fixture": name,
                "kernel": spec.entry,
                "source": spec.metal_source,
                "grid": list(spec.grid),
                "threads": list(spec.threads),
                "warmup": warmup,
                "iters": iters,
                "batch_dispatches": batch_dispatches,
                "median_ms": round(med_ms, 4),
                "min_ms": round(min_ms, 4),
                "p95_ms": round(p95_ms, 4),
                "bytes_moved": int(spec.bytes_moved),
                "flops": int(spec.flops),
                "gb_s": round(gb_s, 2),
                "gflops": round(gflops, 2),
            }
        finally:
            for bid in buf_ids:
                self._lib.yg_release_buffer(self._ctx, bid)

    def run_fixture(
        self,
        fixture: BenchFixture,
        *,
        warmup: int = 5,
        iters: int = 20,
    ) -> dict[str, Any]:
        if fixture.builder is None:
            raise ValueError(f"Fixture {fixture.name!r} is not a single-kernel microbench fixture")
        return self.run_spec(fixture.builder(), name=fixture.name, warmup=warmup, iters=iters)


def profile_vision_mmproj(
    mmproj_path: str | Path,
    fixtures: list[BenchFixture],
    *,
    warmup: int = 1,
    iters: int = 3,
) -> dict[str, Any]:
    """Benchmark and per-kernel profile NativeMetalVisionEncoder on deterministic PNG fixtures."""
    from ygaraty.multimodal.image import decode_image_source, extract_qwen_patches
    from ygaraty.multimodal.metal_vision import NativeMetalVisionEncoder

    enc = NativeMetalVisionEncoder(mmproj_path)
    try:
        gpu_name = None
        try:
            name_buf = ctypes.create_string_buffer(256)
            enc._lib.yg_name(enc._ctx, name_buf)
            gpu_name = name_buf.value.decode("utf-8", errors="replace")
        except Exception:
            pass
        results: list[dict[str, Any]] = []
        cfg = enc.cfg
        for fx in fixtures:
            w = int(fx.params["width"])
            h = int(fx.params["height"])
            png = make_deterministic_png(w, h)
            uri = f"data:image/png;base64,{base64.b64encode(png).decode()}"
            rgb = decode_image_source(uri)
            patches, grid_thw = extract_qwen_patches(
                rgb,
                patch_size=cfg.patch_size,
                spatial_merge_size=cfg.spatial_merge_size,
                temporal_patch_size=cfg.temporal_patch_size,
                min_pixels=cfg.min_pixels,
                max_pixels=min(cfg.max_pixels, enc.max_patches * cfg.patch_size * cfg.patch_size),
                image_mean=cfg.image_mean,
                image_std=cfg.image_std,
            )
            prof = enc.profile_patches(patches, grid_thw, warmup=warmup, iters=iters)
            results.append({"fixture": fx.name, "width": w, "height": h, **prof})
        return {
            "schema": 1,
            "suite": "vision",
            "mmproj": str(Path(mmproj_path).name),
            "config": {
                "layers": cfg.num_layers,
                "hidden": cfg.hidden_size,
                "intermediate": cfg.intermediate_size,
                "heads": cfg.num_heads,
                "projection_dim": cfg.projection_dim,
            },
            "environment": collect_environment(gpu_name=gpu_name),
            "results": results,
        }
    finally:
        enc.close()
