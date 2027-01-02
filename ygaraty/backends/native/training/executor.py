"""Native Apple Metal resident training executor (zero-Deno, single-command-buffer rounds).

Compiles and caches libmetal_training.dylib under ~/.cache/ygaraty/native/,
allocates one unified-memory MTLBuffer arena, and executes all H local DiLoCo
steps (forward, backward, Adam/Muon) in a single Metal command buffer using
simdgroup_matrix hardware GEMM (FP32 or mixed-precision FP16-compute/FP32-accum).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..native_build import default_cache_root
from .kernel_codegen import CONV_OPS, POINT_OPS

NATIVE_DIR = Path(__file__).resolve().parent
NATIVE_ROOT = NATIVE_DIR.parent
GPU_RUNTIME_H = NATIVE_ROOT / "gpu_runtime.h"
GPU_RUNTIME_VULKAN_H = NATIVE_ROOT / "gpu_runtime_vulkan.h"
VK_MIN_H = NATIVE_ROOT / "vk_min.h"
GPU_RUNTIME_METAL_M = NATIVE_ROOT / "gpu_runtime_metal.m"
GPU_RUNTIME_VULKAN_C = NATIVE_ROOT / "gpu_runtime_vulkan.c"
GPU_RUNTIME_HIP_SRC = NATIVE_ROOT / "gpu_runtime_hip.hip"
METAL_SRC = NATIVE_DIR / "metal_training.metal"
OBJC_SRC = NATIVE_DIR / "metal_training.m"
VULKAN_COMP = NATIVE_DIR / "vulkan_training.comp"
VULKAN_C = NATIVE_DIR / "vulkan_training.c"
HIP_SRC = NATIVE_DIR / "hip_training.hip"


class YGGpuDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_uint32),
        ("device_name", ctypes.c_char * 256),
        ("max_buffer_bytes", ctypes.c_uint64),
        ("max_storage_binding_bytes", ctypes.c_uint64),
        ("max_storage_buffers_per_stage", ctypes.c_uint32),
        ("max_shared_memory_bytes", ctypes.c_uint32),
        ("max_workgroup_invocations", ctypes.c_uint32),
        ("supports_fp16", ctypes.c_uint32),
        ("supports_bf16", ctypes.c_uint32),
    ]


class YGViewDesc(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("offset", ctypes.c_uint32),
        ("stride", ctypes.c_uint32),
    ]


class YGPointDims(ctypes.Structure):
    _fields_ = [
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("op", ctypes.c_uint32),
        ("a", YGViewDesc),
        ("b", YGViewDesc),
        ("c", YGViewDesc),
        ("dest", YGViewDesc),
        ("p0", ctypes.c_float),
        ("p1", ctypes.c_float),
        ("p2", ctypes.c_float),
        ("p3", ctypes.c_float),
        ("p4", ctypes.c_float),
        ("p5", ctypes.c_float),
        ("count", ctypes.c_uint32),
        ("ignore_index", ctypes.c_uint32),
        ("targets_offset", ctypes.c_uint32),
        ("aux_index", ctypes.c_uint32),
    ]


class YGConvDims(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_uint32),
        ("ci", ctypes.c_uint32),
        ("h", ctypes.c_uint32),
        ("w", ctypes.c_uint32),
        ("co", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("op", ctypes.c_uint32),
        ("total", ctypes.c_uint32),
        ("a_offset", ctypes.c_uint32),
        ("b_offset", ctypes.c_uint32),
        ("bias_offset", ctypes.c_uint32),
        ("out_offset", ctypes.c_uint32),
    ]


class _YGTrainOpUnion(ctypes.Union):
    _fields_ = [("point", YGPointDims), ("conv", YGConvDims)]


class YGTrainOp(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_uint32), ("u", _YGTrainOpUnion)]


def is_metal_available() -> bool:
    return (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and shutil.which("clang") is not None
    )


def is_vulkan_available() -> bool:
    return (
        platform.system() == "Linux"
        and shutil.which("glslc") is not None
        and shutil.which("gcc") is not None
    )


def is_native_training_available() -> bool:
    return is_metal_available() or is_hip_available() or is_vulkan_available()


def _build_vulkan_so() -> tuple[Path, Path]:
    h = hashlib.sha256()
    for path in (GPU_RUNTIME_H, GPU_RUNTIME_VULKAN_H, VK_MIN_H, GPU_RUNTIME_VULKAN_C, VULKAN_C, VULKAN_COMP):
        h.update(path.read_bytes())
    digest = h.hexdigest()[:12]
    out_dir = default_cache_root() / f"vulkan-training-{digest}"
    spv_dir = out_dir / "spv"
    so_path = out_dir / "libvulkan_training.so"
    if so_path.is_file() and (spv_dir / "row_fast_f32.spv").is_file():
        return so_path, spv_dir
    spv_dir.mkdir(parents=True, exist_ok=True)
    for shader in ("point_f32", "row_fast_f32", "matmul_f32", "matmul_f16", "conv_f32"):
        subprocess.run(
            [
                "glslc",
                "--target-env=vulkan1.2",
                "-O",
                f"-DSHADER_{shader}",
                str(VULKAN_COMP),
                "-o",
                str(spv_dir / f"{shader}.spv"),
            ],
            check=True,
        )
    tmp = so_path.with_suffix(".tmp.so")
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wno-unused-function",
            f"-I{NATIVE_ROOT}",
            f"-I{NATIVE_DIR}",
            str(GPU_RUNTIME_VULKAN_C),
            str(VULKAN_C),
            "-o",
            str(tmp),
            "-lvulkan",
            "-lm",
        ],
        check=True,
    )
    os.replace(tmp, so_path)
    return so_path, spv_dir


def is_hip_available() -> bool:
    """Return True on Linux when ROCm hipcc + /dev/kfd + hip_training.hip are available."""
    return (
        platform.system() == "Linux"
        and HIP_SRC.is_file()
        and Path("/dev/kfd").exists()
        and shutil.which("hipcc") is not None
    )


def _build_hip_so() -> Path:
    h = hashlib.sha256()
    for path in (GPU_RUNTIME_H, GPU_RUNTIME_HIP_SRC, HIP_SRC):
        h.update(path.read_bytes())
    digest = h.hexdigest()[:12]
    out_dir = default_cache_root() / f"hip-training-{digest}"
    so_path = out_dir / "libhip_training.so"
    if so_path.is_file():
        return so_path
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = so_path.with_suffix(".tmp.so")
    subprocess.run(
        [
            "hipcc",
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{NATIVE_ROOT}",
            str(GPU_RUNTIME_HIP_SRC),
            str(HIP_SRC),
            "-o",
            str(tmp),
            "-lrocblas",
        ],
        check=True,
    )
    os.replace(tmp, so_path)
    return so_path


def _build_dylib() -> Path:
    h = hashlib.sha256()
    for path in (GPU_RUNTIME_H, GPU_RUNTIME_METAL_M, OBJC_SRC, METAL_SRC):
        h.update(path.read_bytes())
    digest = h.hexdigest()[:12]
    out_dir = default_cache_root() / f"metal-training-{digest}"
    dylib = out_dir / "libmetal_training.dylib"
    if dylib.is_file():
        return dylib
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = dylib.with_suffix(".tmp.dylib")
    subprocess.run(
        [
            "clang",
            "-O3",
            "-fobjc-arc",
            "-shared",
            f"-I{NATIVE_ROOT}",
            "-framework",
            "Metal",
            "-framework",
            "MetalPerformanceShaders",
            "-framework",
            "Foundation",
            str(GPU_RUNTIME_METAL_M),
            str(OBJC_SRC),
            "-o",
            str(tmp),
        ],
        check=True,
    )
    os.replace(tmp, dylib)
    return dylib


_VIEW_STRIDE_FP16_BIT = 0x80000000

_FP16_SAFE_FWD_OPS = frozenset(
    {
        "embedding",
        "matmul",
        "add",
        "add_bias",
        "mul",
        "scale",
        "relu",
        "silu",
        "sigmoid",
        "tanh",
        "layer_norm",
        "rms_norm",
        "rope",
        "dropout",
        "mha_causal_fwd",
        "mha_cross_fwd",
        "transpose",
        "copy",
    }
)


@dataclass
class _Slot:
    offset: int
    size: int
    refs: int = 0


@dataclass
class _View:
    slot: _Slot
    shape: tuple[int, int]
    offset: int
    stride: int
    is_fp16: bool = False

    def to_c(self) -> YGViewDesc:
        st = self.stride | _VIEW_STRIDE_FP16_BIT if self.is_fp16 else self.stride
        return YGViewDesc(self.shape[0], self.shape[1], self.offset, st)

    def portion(self, region) -> _View:
        if not region:
            return self
        if self.is_fp16:
            raise RuntimeError("Sub-region portion is only supported on FP32 views")
        r0, r1, c0, c1 = region
        return _View(
            self.slot,
            (r1 - r0, c1 - c0),
            self.offset + r0 * self.stride + c0,
            self.stride,
            is_fp16=False,
        )


class _ArenaAllocator:
    def __init__(self):
        self.cursor = 0
        self.free: dict[int, list[_Slot]] = {}

    def take(self, shape: tuple[int, int], *, fp16: bool = False) -> _View:
        elems = int(shape[0]) * int(shape[1])
        words = (elems + 1) // 2 if fp16 else elems
        aligned = (words + 15) & ~15
        bucket = self.free.get(aligned)
        if bucket:
            slot = bucket.pop()
            slot.refs = 1
        else:
            # Align to 16 floats (64 bytes) for clean GPU memory access.
            slot = _Slot(self.cursor, aligned, refs=1)
            self.cursor += aligned
        return _View(
            slot,
            (int(shape[0]), int(shape[1])),
            slot.offset,
            int(shape[1]),
            is_fp16=fp16,
        )

    def take_fresh(self, shape: tuple[int, int]) -> _View:
        """Allocate a pinned slot directly from the tail (never reusing scratch)."""
        size = int(shape[0]) * int(shape[1])
        aligned = (size + 15) & ~15
        slot = _Slot(self.cursor, aligned, refs=2)
        self.cursor += aligned
        return _View(slot, (int(shape[0]), int(shape[1])), slot.offset, int(shape[1]))

    def retain(self, view: _View) -> _View:
        view.slot.refs += 1
        return view

    def release(self, view: _View) -> None:
        view.slot.refs -= 1
        if view.slot.refs < 0:
            raise RuntimeError("Metal arena refcount underflow")
        if view.slot.refs == 0:
            self.free.setdefault(view.slot.size, []).append(view.slot)


def _state_refs(plan):
    if getattr(plan, "state_parameters", None) is not None:
        return plan.state_parameters
    return {
        "m": {n: f"adam_m_{p}" for n, p in plan.parameters.items()},
        "v": {n: f"adam_v_{p}" for n, p in plan.parameters.items()},
    }


class NativeTrainingExecutor:
    """Native Metal / Vulkan / ROCm HIP GPU executor for resident Tape training."""

    def __init__(
        self,
        *,
        mixed_precision: bool = False,
        backend: str = "auto",
        fp16_activations: bool | None = None,
    ):
        env_backend = os.environ.get("YGARATY_NATIVE_BACKEND", "").strip().lower()
        if backend == "auto" and env_backend in ("metal", "hip", "vulkan"):
            backend = env_backend
        if backend == "auto":
            if is_metal_available():
                backend = "metal"
            elif is_hip_available():
                backend = "hip"
            elif is_vulkan_available():
                backend = "vulkan"
            else:
                raise RuntimeError("Neither Apple Metal, AMD ROCm/HIP, nor Linux Vulkan toolchain is available")
        self.backend = backend
        self.mixed_precision = mixed_precision
        if backend == "metal":
            lib_path = _build_dylib()
            init_arg = str(METAL_SRC).encode("utf-8")
        elif backend == "hip":
            lib_path = _build_hip_so()
            init_arg = b""
        elif backend == "vulkan":
            lib_path, spv_dir = _build_vulkan_so()
            init_arg = str(spv_dir).encode("utf-8")
        else:
            raise ValueError(f"Unknown backend: {backend}")
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.yg_train_ctx_create.argtypes = [ctypes.c_char_p]
        self._lib.yg_train_ctx_create.restype = ctypes.c_void_p
        self._lib.yg_train_ctx_destroy.argtypes = [ctypes.c_void_p]
        self._lib.yg_train_ctx_destroy.restype = None
        self._lib.yg_train_device_name.argtypes = [ctypes.c_void_p]
        self._lib.yg_train_device_name.restype = ctypes.c_char_p
        self._lib.yg_train_ensure_arena.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._lib.yg_train_ensure_arena.restype = ctypes.POINTER(ctypes.c_float)
        self._lib.yg_train_ensure_targets.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._lib.yg_train_ensure_targets.restype = ctypes.POINTER(ctypes.c_uint32)
        self._lib.yg_train_execute_ops.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(YGTrainOp),
            ctypes.c_uint32,
        ]
        self._lib.yg_train_execute_ops.restype = ctypes.c_int
        self._has_sync = hasattr(self._lib, "yg_train_upload_arena")
        if self._has_sync:
            self._lib.yg_train_upload_arena.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            self._lib.yg_train_upload_arena.restype = ctypes.c_int
            self._lib.yg_train_download_arena.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            self._lib.yg_train_download_arena.restype = ctypes.c_int
        self._has_device_info = hasattr(self._lib, "yg_train_device_info")
        if self._has_device_info:
            self._lib.yg_train_device_info.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(YGGpuDeviceInfo),
            ]
            self._lib.yg_train_device_info.restype = ctypes.c_int

        self._ctx = self._lib.yg_train_ctx_create(init_arg)
        if not self._ctx:
            raise RuntimeError(f"Failed to initialize {backend} training context")
        self.device_name = self._lib.yg_train_device_name(self._ctx).decode("utf-8")
        self.device_info: YGGpuDeviceInfo | None = None
        if self._has_device_info:
            info = YGGpuDeviceInfo()
            if self._lib.yg_train_device_info(self._ctx, ctypes.byref(info)) == 0:
                self.device_info = info
        hw_fp16 = bool(self.device_info.supports_fp16) if self.device_info is not None else True
        self.fp16_activations = (
            bool(self.mixed_precision and hw_fp16)
            if fp16_activations is None
            else bool(fp16_activations and hw_fp16)
        )

    def _upload_arena(self, offset: int, count: int) -> None:
        if self._has_sync and count > 0:
            if self._lib.yg_train_upload_arena(self._ctx, offset, count) != 0:
                raise RuntimeError(f"GPU upload failed (offset={offset}, count={count})")

    def _download_arena(self, offset: int, count: int) -> None:
        if self._has_sync and count > 0:
            if self._lib.yg_train_download_arena(self._ctx, offset, count) != 0:
                raise RuntimeError(f"GPU download failed (offset={offset}, count={count})")

    def close(self):
        if getattr(self, "_ctx", None):
            self._lib.yg_train_ctx_destroy(self._ctx)
            self._ctx = None

    def __del__(self):
        self.close()

    def run_round(self, plans, weights, moments):
        """Execute H compiled StepPlans in ONE Metal command buffer.

        Returns (final_weights, final_moments, losses, stats).
        """
        t_start = time.perf_counter()
        arena = _ArenaAllocator()
        zero = arena.take((1, 1))
        ops: list[YGTrainOp] = []
        init_uploads: list[tuple[int, np.ndarray]] = []
        targets_list: list[int] = []
        loss_views: list[_View] = []
        matmul_kind = 2 if self.mixed_precision else 1
        matmul_count = 0

        def schedule_upload(arr: np.ndarray) -> _View:
            v = arena.take_fresh(arr.shape)
            init_uploads.append((v.offset, np.asarray(arr, dtype=np.float32, order="C")))
            return v

        # Upload initial weights and moments once at step 0.
        w_views = {n: schedule_upload(arr) for n, arr in weights.items()}
        m_views = {
            kind: {n: schedule_upload(arr) for n, arr in moments[kind].items()}
            for kind in ("m", "v")
        }

        def emit_point(
            op_code,
            args,
            dest: _View,
            attrs=None,
            targets_offset=0,
            k_override=None,
            aux_override=None,
        ):
            attrs = attrs or {}
            a = args[0] if len(args) > 0 else zero
            b = args[1] if len(args) > 1 else zero
            c = args[2] if len(args) > 2 else zero
            p0 = float(
                attrs.get("factor", 0.0)
                if op_code == 3
                else attrs.get("clip_norm", 0.0)
                if op_code == 16
                else attrs.get("label_smoothing", 0.0)
                if op_code in (14, 15)
                else attrs.get("scale", 0.0)
                if op_code in (25, 26, 28, 29, 30)
                else attrs.get("prob", 0.0)
                if op_code == 27
                else attrs.get("theta", 10000.0)
                if op_code in (35, 36)
                else attrs.get("learning_rate", 0.0)
            )
            beta1 = float(attrs.get("beta1", 0.0))
            beta2 = float(attrs.get("beta2", 0.0))
            p1_val = float(attrs.get("weight_decay", 0.0)) if op_code == 13 else beta1
            eps = float(attrs.get("epsilon", 0.0))
            step_num = int(attrs.get("step", 1))
            t_arr = attrs.get("targets")
            ignore = (
                attrs.get("kv_seq_len", attrs.get("src_seq_len"))
                if op_code in (28, 29, 30)
                else attrs.get("ignore_index")
            )
            ignore_u32 = 0xFFFFFFFF if ignore is None else int(ignore)
            count = int(
                attrs.get(
                    "tag",
                    attrs.get(
                        "seq_len",
                        attrs.get(
                            "count",
                            sum(1 for x in t_arr if x != ignore) if t_arr is not None else 0,
                        ),
                    ),
                )
            )
            aux_index = (
                int(aux_override)
                if aux_override is not None
                else int(attrs.get("seed", attrs.get("head_dim", attrs.get("index", 0))))
            )
            dims = YGPointDims(
                m=dest.shape[0],
                n=dest.shape[1],
                k=a.shape[1] if k_override is None else int(k_override),
                op=op_code,
                a=a.to_c(),
                b=b.to_c(),
                c=c.to_c(),
                dest=dest.to_c(),
                p0=p0,
                p1=p1_val,
                p2=beta2,
                p3=eps,
                p4=float(1.0 - beta1**step_num) if beta1 else 1.0,
                p5=float(1.0 - beta2**step_num) if beta2 else 1.0,
                count=count,
                ignore_index=ignore_u32,
                targets_offset=targets_offset,
                aux_index=aux_index,
            )
            op = YGTrainOp(kind=0)
            op.u.point = dims
            ops.append(op)

        def compact(v: _View) -> _View:
            if v.offset == v.slot.offset and v.stride == v.shape[1] and not v.is_fp16:
                return arena.retain(v)
            out = arena.take(v.shape)
            emit_point(0, [v], out)
            return out

        for plan in plans:
            refs = _state_refs(plan)
            values: dict[str, _View] = {}
            for cid, arr in plan.constants.items():
                values[cid] = schedule_upload(arr)
            for name, pid in plan.parameters.items():
                values[pid] = arena.retain(w_views[name])
            for kind in ("m", "v"):
                for name, sid in refs[kind].items():
                    values[sid] = arena.retain(m_views[kind][name])

            keep = {plan.loss, *plan.updates.values()}
            fp32_required = {
                inp.value
                for task in plan.tasks
                if task.op in CONV_OPS or task.op == "slice_columns" or any(i.region for i in task.inputs)
                for inp in task.inputs
            }
            seen_loss = False
            remaining: dict[str, int] = {}
            for t in plan.tasks:
                for dep in {inp.value for inp in t.inputs}:
                    remaining[dep] = remaining.get(dep, 0) + 1

            for t in plan.tasks:
                args = [values[inp.value].portion(inp.region) for inp in t.inputs]
                shape = (int(t.shape[0]), int(t.shape[1]))
                use_fp16 = (
                    self.fp16_activations
                    and not seen_loss
                    and t.op in _FP16_SAFE_FWD_OPS
                    and shape[0] * shape[1] >= 1024
                    and t.id not in keep
                    and t.id not in fp32_required
                    and t.attrs.get("precision") != "fp32"
                )
                if t.op in ("assemble", "add_many") and len(args) == 1 and args[0].shape == shape:
                    out = arena.retain(args[0])
                elif t.op == "assemble":
                    out = arena.take(shape)
                    for arg, blk in zip(args, t.attrs["blocks"]):
                        emit_point(0, [arg], out.portion(blk))
                elif t.op == "concat_columns":
                    out = arena.take(shape)
                    col_off = 0
                    for arg in args:
                        w = arg.shape[1]
                        emit_point(0, [arg], out.portion([0, shape[0], col_off, col_off + w]))
                        col_off += w
                elif t.op == "slice_columns":
                    out = arena.take(shape)
                    st = int(t.attrs["start"])
                    wd = int(t.attrs["width"])
                    emit_point(0, [args[0].portion([0, shape[0], st, st + wd])], out)
                elif t.op == "slice_backward":
                    out = arena.take(shape)
                    st = int(t.attrs["start"])
                    wd = int(t.attrs["width"])
                    emit_point(0, [zero], out)
                    emit_point(0, [args[0]], out.portion([0, shape[0], st, st + wd]))
                elif t.op == "add_many":
                    out = arena.retain(args[0])
                    for arg in args[1:]:
                        nxt = arena.take(shape)
                        emit_point(1, [out, arg], nxt)
                        arena.release(out)
                        out = nxt
                elif t.op == "matmul":
                    out = arena.take(shape, fp16=use_fp16)
                    dims = YGPointDims(
                        m=shape[0],
                        n=shape[1],
                        k=args[0].shape[1],
                        op=0,
                        a=args[0].to_c(),
                        b=args[1].to_c(),
                        c=zero.to_c(),
                        dest=out.to_c(),
                    )
                    op = YGTrainOp(kind=matmul_kind)
                    op.u.point = dims
                    ops.append(op)
                    matmul_count += 1
                elif t.op in CONV_OPS:
                    out = arena.take(shape)
                    packed = [compact(v) for v in args]
                    a = t.attrs
                    n, ci, h, w = int(a["batch"]), int(a["in_channels"]), int(a["height"]), int(a["width"])
                    co = int(a.get("out_channels", ci))
                    k = int(a.get("kernel", 3))
                    cdims = YGConvDims(
                        n=n,
                        ci=ci,
                        h=h,
                        w=w,
                        co=co,
                        k=k,
                        op=CONV_OPS[t.op],
                        total=shape[0] * shape[1],
                        a_offset=packed[0].offset,
                        b_offset=packed[1].offset if len(packed) > 1 else zero.offset,
                        bias_offset=packed[2].offset if len(packed) > 2 else zero.offset,
                        out_offset=out.offset,
                    )
                    op = YGTrainOp(kind=3)
                    op.u.conv = cdims
                    ops.append(op)
                    for v in packed:
                        arena.release(v)
                elif t.op in POINT_OPS:
                    out = arena.take(shape, fp16=use_fp16)
                    op_code = POINT_OPS[t.op]
                    t_offset = 0xFFFFFFFF if op_code in (28, 29, 30) else 0
                    if "targets" in t.attrs:
                        t_offset = len(targets_list)
                        targets_list.extend(int(x) for x in t.attrs["targets"])
                    elif "ids" in t.attrs:
                        t_offset = len(targets_list)
                        targets_list.extend(int(x) for x in t.attrs["ids"])
                    elif "src_ids" in t.attrs:
                        t_offset = len(targets_list)
                        targets_list.extend(int(x) for x in t.attrs["src_ids"])
                    scratch = None
                    dh_val = int(t.attrs.get("head_dim", 0))
                    if op_code == 26 and 0 < dh_val <= 128:
                        h_q = max(1, args[1].shape[1] // dh_val)
                        scratch = arena.take((args[0].shape[0], 2 * h_q))
                        emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val)
                        emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val | 0x10000)
                    elif op_code == 30 and 0 < dh_val <= 128:
                        h_q = max(1, args[0].shape[1] // dh_val)
                        scratch = arena.take((args[0].shape[0], 2 * h_q))
                        emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val)
                        emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val | 0x10000)
                    else:
                        emit_point(op_code, args, out, t.attrs, t_offset)
                    if scratch is not None:
                        arena.release(scratch)
                else:
                    raise NotImplementedError(f"Unsupported Metal training op: {t.op}")

                if t.id == plan.loss:
                    seen_loss = True
                values[t.id] = out
                for dep in {inp.value for inp in t.inputs}:
                    remaining[dep] -= 1
                    if remaining[dep] == 0 and dep not in keep:
                        arena.release(values.pop(dep))
                if remaining.get(t.id, 0) == 0 and t.id not in keep:
                    arena.release(values.pop(t.id))

            loss_views.append(arena.retain(values[plan.loss]))
            next_w = {n: arena.retain(values[plan.updates[pid]]) for n, pid in plan.parameters.items()}
            next_m = {
                kind: {n: arena.retain(values[plan.updates[sid]]) for n, sid in refs[kind].items()}
                for kind in ("m", "v")
            }
            for v in w_views.values():
                arena.release(v)
            for kind in ("m", "v"):
                for v in m_views[kind].values():
                    arena.release(v)
            for v in values.values():
                arena.release(v)
            w_views, m_views = next_w, next_m

        # Populate unified-memory arena and targets buffer (zero-copy on Apple Silicon).
        arena_ptr = self._lib.yg_train_ensure_arena(self._ctx, arena.cursor)
        if not arena_ptr:
            raise RuntimeError("Failed to allocate Metal training arena")
        arena_np = np.ctypeslib.as_array(arena_ptr, shape=(arena.cursor,))
        arena_np[0] = 0.0
        for offset, arr in init_uploads:
            flat = arr.ravel()
            arena_np[offset : offset + flat.size] = flat
        self._upload_arena(0, arena.cursor)

        t_len = max(1, len(targets_list))
        targets_ptr = self._lib.yg_train_ensure_targets(self._ctx, t_len)
        if targets_list:
            targets_np = np.ctypeslib.as_array(targets_ptr, shape=(t_len,))
            targets_np[: len(targets_list)] = np.asarray(targets_list, dtype=np.uint32)

        c_ops = (YGTrainOp * len(ops))(*ops)
        t_gpu0 = time.perf_counter()
        rc = self._lib.yg_train_execute_ops(self._ctx, c_ops, len(ops))
        gpu_seconds = time.perf_counter() - t_gpu0
        if rc != 0:
            raise RuntimeError(f"Metal training execution failed with code {rc}")
        self._download_arena(0, arena.cursor)

        def read_view(v: _View) -> np.ndarray:
            if v.stride == v.shape[1]:
                return (
                    arena_np[v.offset : v.offset + v.shape[0] * v.shape[1]]
                    .reshape(v.shape)
                    .astype(np.float64, copy=True)
                )
            rows = [
                arena_np[v.offset + r * v.stride : v.offset + r * v.stride + v.shape[1]]
                for r in range(v.shape[0])
            ]
            return np.stack(rows, axis=0).astype(np.float64)

        final_weights = {n: read_view(v) for n, v in w_views.items()}
        final_moments = {
            kind: {n: read_view(v) for n, v in m_views[kind].items()}
            for kind in ("m", "v")
        }
        losses = [float(arena_np[v.offset]) for v in loss_views]
        stats = dict(
            device=self.device_name,
            backend=self.backend,
            mixed_precision=self.mixed_precision,
            gpu_tasks=len(ops),
            matmul_tasks=matmul_count,
            arena_bytes=arena.cursor * 4,
            gpu_seconds=gpu_seconds,
            total_seconds=time.perf_counter() - t_start,
        )
        return final_weights, final_moments, losses, stats

    def compile_step_schedule(
        self,
        plan,
        weights,
        moments,
        *,
        keep_ids=None,
        copy_weights_back=True,
        phase_markers=None,
        phase_copy_backs=None,
        zero_constants_at_end=None,
    ):
        """Compile a single StepPlan once into a reusable YGTrainOp C array + arena layout."""
        arena = _ArenaAllocator()
        zero = arena.take((1, 1))
        ops: list[YGTrainOp] = []
        weight_in_views = {n: arena.take_fresh(arr.shape) for n, arr in weights.items()}
        moment_in_views = {
            kind: {n: arena.take_fresh(arr.shape) for n, arr in moments[kind].items()}
            for kind in ("m", "v")
        }
        const_in_views = {
            cid: arena.take_fresh(arr.shape) for cid, arr in plan.constants.items()
        }
        targets_list: list[int] = []
        id_slices: list[tuple[int, int]] = []
        src_id_slices: list[tuple[int, int]] = []
        target_slices: list[tuple[int, int]] = []
        named_id_slices: dict[str, list[tuple[int, int]]] = {}
        named_target_slices: dict[str, list[tuple[int, int]]] = {}
        adam_op_indices: list[tuple[int, float, float]] = []
        sgd_op_indices: list[tuple[int, float]] = []
        ce_op_indices: list[tuple[int, int]] = []
        named_ce_op_indices: dict[str, list[tuple[int, int]]] = {}
        dropout_op_indices: list[tuple[int, float]] = []
        causal_mha_op_indices: list[int] = []
        enc_mha_op_indices: list[int] = []
        cross_mha_op_indices: list[int] = []
        loss_op_count = 0
        matmul_kind = 2 if self.mixed_precision else 1
        matmul_count = 0

        def compact(v: _View) -> _View:
            if v.offset == v.slot.offset and v.stride == v.shape[1] and not v.is_fp16:
                return arena.retain(v)
            out = arena.take(v.shape)
            emit_point(0, [v], out)
            return out

        def emit_point(
            op_code,
            args,
            dest: _View,
            attrs=None,
            targets_offset=0,
            k_override=None,
            aux_override=None,
        ):
            attrs = attrs or {}
            a = args[0] if len(args) > 0 else zero
            b = args[1] if len(args) > 1 else zero
            c = args[2] if len(args) > 2 else zero
            p0 = float(
                attrs.get("factor", 0.0)
                if op_code == 3
                else attrs.get("clip_norm", 0.0)
                if op_code == 16
                else attrs.get("label_smoothing", 0.0)
                if op_code in (14, 15)
                else attrs.get("scale", 0.0)
                if op_code in (25, 26, 28, 29, 30)
                else attrs.get("prob", 0.0)
                if op_code == 27
                else attrs.get("theta", 10000.0)
                if op_code in (35, 36)
                else attrs.get("learning_rate", 0.0)
            )
            beta1 = float(attrs.get("beta1", 0.0))
            beta2 = float(attrs.get("beta2", 0.0))
            p1_val = float(attrs.get("weight_decay", 0.0)) if op_code == 13 else beta1
            eps = float(attrs.get("epsilon", 0.0))
            step_num = int(attrs.get("step", 1))
            t_arr = attrs.get("targets")
            ignore = (
                attrs.get("kv_seq_len", attrs.get("src_seq_len"))
                if op_code in (28, 29, 30)
                else attrs.get("ignore_index")
            )
            ignore_u32 = 0xFFFFFFFF if ignore is None else int(ignore)
            count = int(
                attrs.get(
                    "tag",
                    attrs.get(
                        "seq_len",
                        attrs.get(
                            "count",
                            sum(1 for x in t_arr if x != ignore) if t_arr is not None else 0,
                        ),
                    ),
                )
            )
            aux_index = (
                int(aux_override)
                if aux_override is not None
                else int(attrs.get("seed", attrs.get("head_dim", attrs.get("index", 0))))
            )
            dims = YGPointDims(
                m=dest.shape[0],
                n=dest.shape[1],
                k=a.shape[1] if k_override is None else int(k_override),
                op=op_code,
                a=a.to_c(),
                b=b.to_c(),
                c=c.to_c(),
                dest=dest.to_c(),
                p0=p0,
                p1=p1_val,
                p2=beta2,
                p3=eps,
                p4=float(1.0 - beta1**step_num) if beta1 else 1.0,
                p5=float(1.0 - beta2**step_num) if beta2 else 1.0,
                count=count,
                ignore_index=ignore_u32,
                targets_offset=targets_offset,
                aux_index=aux_index,
            )
            op = YGTrainOp(kind=0)
            op.u.point = dims
            if op_code == 13:
                adam_op_indices.append((len(ops), beta1, beta2))
            elif op_code == 17:
                sgd_op_indices.append((len(ops), float(attrs.get("lr_scale", 1.0))))
            elif op_code in (14, 15):
                ce_op_indices.append((len(ops), ignore_u32))
                tname = attrs.get("target_name")
                if tname:
                    named_ce_op_indices.setdefault(str(tname), []).append(
                        (len(ops), ignore_u32)
                    )
            elif op_code == 27:
                dropout_op_indices.append((len(ops), p0))
            elif op_code in (25, 26):
                causal_mha_op_indices.append(len(ops))
            elif op_code in (28, 29, 30):
                role = attrs.get("attn_role")
                if role == "enc_self" or (role is None and a.shape[0] == b.shape[0] and count == ignore_u32):
                    enc_mha_op_indices.append(len(ops))
                else:
                    cross_mha_op_indices.append(len(ops))
            ops.append(op)

        refs = _state_refs(plan)
        values: dict[str, _View] = {}
        for cid, v in const_in_views.items():
            values[cid] = arena.retain(v)
        for name, pid in plan.parameters.items():
            values[pid] = arena.retain(weight_in_views[name])
        for kind in ("m", "v"):
            for name, sid in refs[kind].items():
                values[sid] = arena.retain(moment_in_views[kind][name])

        phase_cb_sources = {
            src_id
            for pairs in (phase_copy_backs or {}).values()
            for src_id, _dst in pairs
        }
        keep = {plan.loss, *plan.updates.values(), *(keep_ids or ()), *phase_cb_sources}
        fp32_required = {
            inp.value
            for task in plan.tasks
            if task.op in CONV_OPS or task.op == "slice_columns" or any(i.region for i in task.inputs)
            for inp in task.inputs
        }
        fwd_end_tid = (phase_markers or {}).get("fwd_end")
        seen_loss = False
        op_marks: dict[str, int] = {}
        phase_ops: dict[str, int] = {}
        marker_by_task: dict[str, list[str]] = {}
        for mname, tid in (phase_markers or {}).items():
            marker_by_task.setdefault(tid, []).append(mname)
        remaining: dict[str, int] = {}
        for t in plan.tasks:
            for dep in {inp.value for inp in t.inputs}:
                remaining[dep] = remaining.get(dep, 0) + 1

        for t in plan.tasks:
            args = [values[inp.value].portion(inp.region) for inp in t.inputs]
            shape = (int(t.shape[0]), int(t.shape[1]))
            use_fp16 = (
                self.fp16_activations
                and not seen_loss
                and t.op in _FP16_SAFE_FWD_OPS
                and shape[0] * shape[1] >= 1024
                and t.id not in keep
                and t.id not in fp32_required
                and t.attrs.get("precision") != "fp32"
            )
            if t.op in ("assemble", "add_many") and len(args) == 1 and args[0].shape == shape:
                out = arena.retain(args[0])
            elif t.op == "assemble":
                out = arena.take(shape)
                for arg, blk in zip(args, t.attrs["blocks"]):
                    emit_point(0, [arg], out.portion(blk))
            elif t.op == "concat_columns":
                out = arena.take(shape)
                col_off = 0
                for arg in args:
                    w = arg.shape[1]
                    emit_point(0, [arg], out.portion([0, shape[0], col_off, col_off + w]))
                    col_off += w
            elif t.op == "slice_columns":
                out = arena.take(shape)
                st = int(t.attrs["start"])
                wd = int(t.attrs["width"])
                emit_point(0, [args[0].portion([0, shape[0], st, st + wd])], out)
            elif t.op == "slice_backward":
                out = arena.take(shape)
                st = int(t.attrs["start"])
                wd = int(t.attrs["width"])
                emit_point(0, [zero], out)
                emit_point(0, [args[0]], out.portion([0, shape[0], st, st + wd]))
            elif t.op == "add_many":
                out = arena.retain(args[0])
                for arg in args[1:]:
                    nxt = arena.take(shape)
                    emit_point(1, [out, arg], nxt)
                    arena.release(out)
                    out = nxt
            elif t.op == "matmul":
                out = arena.take(shape, fp16=use_fp16)
                dims = YGPointDims(
                    m=shape[0],
                    n=shape[1],
                    k=args[0].shape[1],
                    op=0,
                    a=args[0].to_c(),
                    b=args[1].to_c(),
                    c=zero.to_c(),
                    dest=out.to_c(),
                )
                mk = 1 if t.attrs.get("precision") == "fp32" else matmul_kind
                op = YGTrainOp(kind=mk)
                op.u.point = dims
                ops.append(op)
                matmul_count += 1
            elif t.op in CONV_OPS:
                out = arena.take(shape)
                packed = [compact(v) for v in args]
                a = t.attrs
                n, ci, h, w = (
                    int(a["batch"]),
                    int(a["in_channels"]),
                    int(a["height"]),
                    int(a["width"]),
                )
                co = int(a.get("out_channels", ci))
                k = int(a.get("kernel", 3))
                cdims = YGConvDims(
                    n=n,
                    ci=ci,
                    h=h,
                    w=w,
                    co=co,
                    k=k,
                    op=CONV_OPS[t.op],
                    total=shape[0] * shape[1],
                    a_offset=packed[0].offset,
                    b_offset=packed[1].offset if len(packed) > 1 else zero.offset,
                    bias_offset=packed[2].offset if len(packed) > 2 else zero.offset,
                    out_offset=out.offset,
                )
                op = YGTrainOp(kind=3)
                op.u.conv = cdims
                ops.append(op)
                for v in packed:
                    arena.release(v)
            elif t.op in POINT_OPS:
                out = arena.take(shape, fp16=use_fp16)
                op_code = POINT_OPS[t.op]
                t_offset = 0xFFFFFFFF if op_code in (28, 29, 30) else 0
                if "targets" in t.attrs:
                    t_offset = len(targets_list)
                    vals = [int(x) for x in t.attrs["targets"]]
                    targets_list.extend(vals)
                    sl = (t_offset, t_offset + len(vals))
                    target_slices.append(sl)
                    tname = t.attrs.get("target_name")
                    if tname:
                        named_target_slices.setdefault(str(tname), []).append(sl)
                elif "ids" in t.attrs:
                    t_offset = len(targets_list)
                    vals = [int(x) for x in t.attrs["ids"]]
                    targets_list.extend(vals)
                    sl = (t_offset, t_offset + len(vals))
                    id_slices.append(sl)
                    iname = t.attrs.get("input_name")
                    if iname:
                        named_id_slices.setdefault(str(iname), []).append(sl)
                elif "src_ids" in t.attrs:
                    t_offset = len(targets_list)
                    vals = [int(x) for x in t.attrs["src_ids"]]
                    targets_list.extend(vals)
                    sl = (t_offset, t_offset + len(vals))
                    src_id_slices.append(sl)
                    iname = t.attrs.get("input_name")
                    if iname:
                        named_id_slices.setdefault(str(iname), []).append(sl)
                scratch = None
                dh_val = int(t.attrs.get("head_dim", 0))
                if op_code == 26 and 0 < dh_val <= 128:
                    h_q = max(1, args[1].shape[1] // dh_val)
                    scratch = arena.take((args[0].shape[0], 2 * h_q))
                    emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val)
                    emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val | 0x10000)
                elif op_code == 30 and 0 < dh_val <= 128:
                    h_q = max(1, args[0].shape[1] // dh_val)
                    scratch = arena.take((args[0].shape[0], 2 * h_q))
                    emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val)
                    emit_point(op_code, args, out, t.attrs, t_offset, k_override=scratch.offset, aux_override=dh_val | 0x10000)
                else:
                    emit_point(op_code, args, out, t.attrs, t_offset)
                if scratch is not None:
                    arena.release(scratch)
            else:
                raise NotImplementedError(f"Unsupported op in compiled schedule: {t.op}")

            if t.id == plan.loss:
                loss_op_count = len(ops)
                seen_loss = True
            elif fwd_end_tid is not None and t.id == fwd_end_tid:
                seen_loss = True
            values[t.id] = out
            if phase_copy_backs and t.id in phase_copy_backs:
                for src_id, dst_const in phase_copy_backs[t.id]:
                    emit_point(0, [values[src_id]], const_in_views[dst_const])
            if keep_ids and t.id in keep_ids:
                op_marks[t.id] = len(ops)
            if t.id in marker_by_task:
                for mname in marker_by_task[t.id]:
                    phase_ops[mname] = len(ops)
            for dep in {inp.value for inp in t.inputs}:
                remaining[dep] -= 1
                if remaining[dep] == 0 and dep not in keep:
                    arena.release(values.pop(dep))
            if remaining.get(t.id, 0) == 0 and t.id not in keep:
                arena.release(values.pop(t.id))

        # Copy updated weights & moments back into their in-place input slots so
        # subsequent steps run 100% resident on GPU with ZERO host weight copies!
        loss_view = values[plan.loss]
        if copy_weights_back:
            for name, pid in plan.parameters.items():
                if pid in plan.updates:
                    emit_point(0, [values[plan.updates[pid]]], weight_in_views[name])
        for kind in ("m", "v"):
            for name, sid in refs[kind].items():
                if sid not in plan.updates:
                    continue
                emit_point(0, [values[plan.updates[sid]]], moment_in_views[kind][name])
        for cname in zero_constants_at_end or ():
            if cname in const_in_views:
                emit_point(0, [zero], const_in_views[cname])

        c_ops = (YGTrainOp * len(ops))(*ops)
        arena_ptr = self._lib.yg_train_ensure_arena(self._ctx, arena.cursor)
        arena_np = np.ctypeslib.as_array(arena_ptr, shape=(arena.cursor,))
        arena_np[0] = 0.0
        for name, v in weight_in_views.items():
            flat = np.asarray(weights[name], dtype=np.float32).ravel()
            arena_np[v.offset : v.offset + flat.size] = flat
        for kind in ("m", "v"):
            for name, v in moment_in_views[kind].items():
                flat = np.asarray(moments[kind][name], dtype=np.float32).ravel()
                arena_np[v.offset : v.offset + flat.size] = flat
        for cid, v in const_in_views.items():
            flat = np.asarray(plan.constants[cid], dtype=np.float32).ravel()
            arena_np[v.offset : v.offset + flat.size] = flat
        self._upload_arena(0, arena.cursor)

        t_len = max(1, len(targets_list))
        targets_ptr = self._lib.yg_train_ensure_targets(self._ctx, t_len)
        targets_np = np.ctypeslib.as_array(targets_ptr, shape=(t_len,))
        if targets_list:
            targets_np[: len(targets_list)] = np.asarray(targets_list, dtype=np.uint32)

        return dict(
            c_ops=c_ops,
            num_ops=len(ops),
            loss_op_count=loss_op_count,
            op_marks=op_marks,
            phase_ops=phase_ops,
            matmul_count=matmul_count,
            arena_bytes=arena.cursor * 4,
            arena_np=arena_np,
            targets_np=targets_np,
            id_slices=id_slices,
            src_id_slices=src_id_slices,
            target_slices=target_slices,
            named_id_slices=named_id_slices,
            named_target_slices=named_target_slices,
            loss_offset=loss_view.offset,
            weight_views=weight_in_views,
            moment_views=moment_in_views,
            const_views=const_in_views,
            kept_views={tid: values[tid] for tid in (keep_ids or ()) if tid in values},
            adam_op_indices=adam_op_indices,
            sgd_op_indices=sgd_op_indices,
            ce_op_indices=ce_op_indices,
            named_ce_op_indices=named_ce_op_indices,
            dropout_op_indices=dropout_op_indices,
            causal_mha_op_indices=causal_mha_op_indices,
            enc_mha_op_indices=enc_mha_op_indices,
            cross_mha_op_indices=cross_mha_op_indices,
        )

    def set_compiled_bucket(
        self,
        compiled: dict,
        seq_len: int,
        src_seq_len: int | None = None,
        *,
        enc_pos: np.ndarray | None = None,
        dec_pos: np.ndarray | None = None,
    ) -> None:
        """Switch (B, T) length bucket in-place on a fixed-token-budget compiled schedule."""
        c_ops = compiled["c_ops"]
        for idx in compiled["causal_mha_op_indices"]:
            op = c_ops[idx].u.point
            if op.m % seq_len != 0:
                raise ValueError(f"Bucket seq_len={seq_len} does not divide BT={op.m}")
            op.count = int(seq_len)
        if src_seq_len is not None:
            for idx in compiled["enc_mha_op_indices"]:
                op = c_ops[idx].u.point
                if op.m % src_seq_len != 0:
                    raise ValueError(f"Bucket src_seq_len={src_seq_len} does not divide BS={op.m}")
                op.count = int(src_seq_len)
                op.ignore_index = int(src_seq_len)
            for idx in compiled["cross_mha_op_indices"]:
                op = c_ops[idx].u.point
                op.count = int(seq_len)
                op.ignore_index = int(src_seq_len)
        if enc_pos is not None and "enc_pos" in compiled["const_views"]:
            self.set_compiled_constant(compiled, "enc_pos", enc_pos)
        if dec_pos is not None and "dec_pos" in compiled["const_views"]:
            self.set_compiled_constant(compiled, "dec_pos", dec_pos)

    def set_compiled_constant(self, compiled: dict, name: str, arr: np.ndarray) -> None:
        v = compiled["const_views"][name]
        flat = np.asarray(arr, dtype=np.float32).ravel()
        compiled["arena_np"][v.offset : v.offset + flat.size] = flat
        self._upload_arena(v.offset, flat.size)

    def read_compiled_view(self, compiled: dict, name: str) -> np.ndarray:
        v = compiled["kept_views"][name]
        elems = v.shape[0] * v.shape[1]
        if v.is_fp16:
            words = (elems + 1) // 2
            self._download_arena(v.offset, words)
            raw = compiled["arena_np"][v.offset : v.offset + words].view(np.float16)
            return raw[:elems].astype(np.float32).reshape(v.shape).copy()
        self._download_arena(v.offset, elems)
        return compiled["arena_np"][v.offset : v.offset + elems].reshape(v.shape).copy()

    def read_compiled_moments(self, compiled: dict, kind: str = "m") -> dict[str, np.ndarray]:
        arena_np = compiled["arena_np"]
        out: dict[str, np.ndarray] = {}
        for name, v in compiled["moment_views"][kind].items():
            size = v.shape[0] * v.shape[1]
            self._download_arena(v.offset, size)
            out[name] = arena_np[v.offset : v.offset + size].reshape(v.shape).copy()
        return out

    def read_compiled_constant(self, compiled: dict, name: str) -> np.ndarray:
        v = compiled["const_views"][name]
        size = v.shape[0] * v.shape[1]
        self._download_arena(v.offset, size)
        return compiled["arena_np"][v.offset : v.offset + size].reshape(v.shape).copy()

    def load_compiled_moments(
        self, compiled: dict, moments: dict[str, dict[str, np.ndarray]]
    ) -> None:
        arena_np = compiled["arena_np"]
        for kind in ("m", "v"):
            for name, v in compiled["moment_views"][kind].items():
                if name in moments.get(kind, {}):
                    flat = np.asarray(moments[kind][name], dtype=np.float32).ravel()
                    arena_np[v.offset : v.offset + flat.size] = flat
                    self._upload_arena(v.offset, flat.size)

    def set_compiled_step(self, compiled: dict, step_num: int) -> None:
        c_ops = compiled["c_ops"]
        for idx, b1, b2 in compiled["adam_op_indices"]:
            c_ops[idx].u.point.p4 = float(1.0 - b1**step_num) if b1 else 1.0
            c_ops[idx].u.point.p5 = float(1.0 - b2**step_num) if b2 else 1.0

    def run_compiled_range(
        self,
        compiled: dict,
        start_op: int,
        num_ops: int,
        *,
        download_loss: bool = False,
    ) -> float:
        if num_ops <= 0:
            return 0.0
        t0 = time.perf_counter()
        rc = self._lib.yg_train_execute_ops(
            self._ctx, ctypes.byref(compiled["c_ops"][start_op]), num_ops
        )
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(
                f"Compiled GPU range ({start_op}..{start_op + num_ops}) failed with code {rc}"
            )
        if download_loss:
            self._download_arena(compiled["loss_offset"], 1)
        return dt

    def run_compiled_prefix(self, compiled: dict, num_ops: int) -> float:
        return self.run_compiled_range(
            compiled, 0, num_ops, download_loss=True
        )

    def set_compiled_tokens(
        self,
        compiled: dict,
        input_ids: np.ndarray,
        target_ids: np.ndarray,
        src_ids: np.ndarray | None = None,
    ) -> None:
        """Update token/target buffers and dynamic ignore_index counts in-place on GPU."""
        tnp = compiled["targets_np"]
        inp_u32 = np.asarray(input_ids, dtype=np.uint32).ravel()
        tgt_u32 = np.asarray(target_ids, dtype=np.uint32).ravel()
        for lo, hi in compiled["id_slices"]:
            tnp[lo:hi] = inp_u32
        if src_ids is not None:
            src_u32 = np.asarray(src_ids, dtype=np.uint32).ravel()
            for lo, hi in compiled["src_id_slices"]:
                tnp[lo:hi] = src_u32
        for lo, hi in compiled["target_slices"]:
            tnp[lo:hi] = tgt_u32
        c_ops = compiled["c_ops"]
        for idx, ignore_u32 in compiled["ce_op_indices"]:
            valid = int(np.sum(tgt_u32 != np.uint32(ignore_u32)))
            c_ops[idx].u.point.count = max(1, valid)

    def set_compiled_lr(self, compiled: dict, lr: float) -> None:
        """Update Adam/AdamW and Muon/SGD learning rates across all parameter update ops in-place."""
        c_ops = compiled["c_ops"]
        lr_f = float(lr)
        for idx, _, _ in compiled["adam_op_indices"]:
            c_ops[idx].u.point.p0 = lr_f
        for idx, lr_scale in compiled.get("sgd_op_indices", ()):
            c_ops[idx].u.point.p0 = lr_f * lr_scale

    def set_compiled_dropout(
        self, compiled: dict, *, seed: int = 0, training: bool = True
    ) -> None:
        """Toggle dropout on/off and set deterministic step seed across fwd & bwd ops."""
        c_ops = compiled["c_ops"]
        seed_u32 = int(seed) & 0xFFFFFFFF
        for idx, prob in compiled["dropout_op_indices"]:
            c_ops[idx].u.point.p0 = float(prob) if training else 0.0
            c_ops[idx].u.point.aux_index = seed_u32

    def load_compiled_weights(
        self,
        compiled: dict,
        weights: dict[str, np.ndarray],
        *,
        reset_moments: bool = False,
    ) -> None:
        """Copy global weights into the compiled GPU arena in-place."""
        arena_np = compiled["arena_np"]
        for name, v in compiled["weight_views"].items():
            flat = np.asarray(weights[name], dtype=np.float32).ravel()
            arena_np[v.offset : v.offset + flat.size] = flat
            self._upload_arena(v.offset, flat.size)
        if reset_moments:
            for kind in ("m", "v"):
                for v in compiled["moment_views"][kind].values():
                    size = v.shape[0] * v.shape[1]
                    arena_np[v.offset : v.offset + size] = 0.0
                    self._upload_arena(v.offset, size)

    def read_compiled_weights(self, compiled: dict) -> dict[str, np.ndarray]:
        """Read updated local weights out of the compiled GPU arena."""
        arena_np = compiled["arena_np"]
        out: dict[str, np.ndarray] = {}
        for name, v in compiled["weight_views"].items():
            size = v.shape[0] * v.shape[1]
            self._download_arena(v.offset, size)
            out[name] = arena_np[v.offset : v.offset + size].reshape(v.shape).copy()
        return out

    def set_compiled_batch(
        self, compiled: dict, batch: dict[str, np.ndarray]
    ) -> None:
        """Bind any named float inputs, integer embedding IDs, and targets in-place."""
        tnp = compiled["targets_np"]
        c_ops = compiled["c_ops"]
        const_views = compiled["const_views"]
        named_ids = compiled.get("named_id_slices", {})
        named_tgts = compiled.get("named_target_slices", {})
        named_ce = compiled.get("named_ce_op_indices", {})

        for key, arr in batch.items():
            if key in const_views:
                self.set_compiled_constant(compiled, key, arr)
            if key in named_ids:
                u32 = np.asarray(arr, dtype=np.uint32).ravel()
                for lo, hi in named_ids[key]:
                    tnp[lo:hi] = u32
            elif key in ("tokens", "ids", "input_ids", "tgt_tokens") and not named_ids:
                u32 = np.asarray(arr, dtype=np.uint32).ravel()
                for lo, hi in compiled["id_slices"]:
                    tnp[lo:hi] = u32
            elif key in ("src_tokens", "src_ids", "source") and not named_ids:
                u32 = np.asarray(arr, dtype=np.uint32).ravel()
                for lo, hi in compiled["src_id_slices"]:
                    tnp[lo:hi] = u32

            if key in named_tgts:
                u32 = np.asarray(arr, dtype=np.uint32).ravel()
                for lo, hi in named_tgts[key]:
                    tnp[lo:hi] = u32
                for idx, ignore_u32 in named_ce.get(key, ()):
                    valid = int(np.sum(u32 != np.uint32(ignore_u32)))
                    c_ops[idx].u.point.count = max(1, valid)
            elif key in ("targets", "labels", "target_ids") and not named_tgts and compiled["target_slices"]:
                u32 = np.asarray(arr, dtype=np.uint32).ravel()
                for lo, hi in compiled["target_slices"]:
                    tnp[lo:hi] = u32
                for idx, ignore_u32 in compiled["ce_op_indices"]:
                    valid = int(np.sum(u32 != np.uint32(ignore_u32)))
                    c_ops[idx].u.point.count = max(1, valid)

    def eval_compiled_batch(
        self, compiled: dict, batch: dict[str, np.ndarray]
    ) -> float:
        """Run forward-only prefix for any named batch dict (zero weight mutation)."""
        self.set_compiled_batch(compiled, batch)
        self.set_compiled_dropout(compiled, seed=0, training=False)
        rc = self._lib.yg_train_execute_ops(
            self._ctx, compiled["c_ops"], compiled["loss_op_count"]
        )
        if rc != 0:
            raise RuntimeError(f"Compiled GPU eval failed with code {rc}")
        self._download_arena(compiled["loss_offset"], 1)
        return float(compiled["arena_np"][compiled["loss_offset"]])

    def eval_compiled_loss(
        self,
        compiled: dict,
        input_ids: np.ndarray,
        target_ids: np.ndarray,
        src_ids: np.ndarray | None = None,
    ) -> float:
        """Run forward-only prefix of compiled schedule (zero weight mutation, dropout off)."""
        self.set_compiled_tokens(compiled, input_ids, target_ids, src_ids=src_ids)
        self.set_compiled_dropout(compiled, seed=0, training=False)
        rc = self._lib.yg_train_execute_ops(
            self._ctx, compiled["c_ops"], compiled["loss_op_count"]
        )
        if rc != 0:
            raise RuntimeError(f"Compiled GPU eval failed with code {rc}")
        self._download_arena(compiled["loss_offset"], 1)
        return float(compiled["arena_np"][compiled["loss_offset"]])

    def step_compiled(self, compiled: dict, step_num: int) -> tuple[float, float]:
        """Run one compiled step in-place on GPU with zero Python graph overhead."""
        c_ops = compiled["c_ops"]
        for idx, b1, b2 in compiled["adam_op_indices"]:
            c_ops[idx].u.point.p4 = float(1.0 - b1**step_num) if b1 else 1.0
            c_ops[idx].u.point.p5 = float(1.0 - b2**step_num) if b2 else 1.0
        t0 = time.perf_counter()
        rc = self._lib.yg_train_execute_ops(self._ctx, c_ops, compiled["num_ops"])
        dt = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"Compiled GPU step failed with code {rc}")
        self._download_arena(compiled["loss_offset"], 1)
        return float(compiled["arena_np"][compiled["loss_offset"]]), dt


class CpuStepScheduleExecutor:
    """Reference CPU executor sharing the compiled-schedule interface with NativeTrainingExecutor."""

    def __init__(self, *, mixed_precision: bool = False):
        self.backend = "cpu"
        self.device_name = f"CPU ({platform.machine() or 'host'})"
        self.mixed_precision = False

    def close(self) -> None:
        pass

    def compile_step_schedule(
        self,
        plan,
        weights,
        moments,
        *,
        keep_ids=None,
        copy_weights_back=True,
        phase_markers=None,
        phase_copy_backs=None,
        zero_constants_at_end=None,
    ) -> dict:
        from ygaraty.compiler.tasks import Task

        tasks = [
            Task(t.id, t.op, list(t.inputs), tuple(t.shape), dict(t.attrs))
            for t in plan.tasks
        ]
        loss_idx = next(
            (i + 1 for i, t in enumerate(tasks) if t.id == plan.loss), len(tasks)
        )
        op_marks = {
            t.id: i + 1
            for i, t in enumerate(tasks)
            if keep_ids and t.id in keep_ids
        }
        phase_ops: dict[str, int] = {}
        for mname, tid in (phase_markers or {}).items():
            for i, t in enumerate(tasks):
                if t.id == tid:
                    phase_ops[mname] = i + 1
        return dict(
            plan=plan,
            tasks=tasks,
            num_ops=len(tasks),
            loss_task_count=loss_idx,
            op_marks=op_marks,
            phase_ops=phase_ops,
            phase_copy_backs=dict(phase_copy_backs or {}),
            zero_constants_at_end=tuple(zero_constants_at_end or ()),
            arena_bytes=0,
            arena_np=np.zeros(1, dtype=np.float32),
            loss_offset=0,
            last_env={},
            weights={k: np.asarray(v, dtype=np.float32).copy() for k, v in weights.items()},
            moments={
                kind: {k: np.asarray(v, dtype=np.float32).copy() for k, v in moments[kind].items()}
                for kind in ("m", "v")
            },
            constants={
                k: np.asarray(v, dtype=np.float64).copy()
                for k, v in plan.constants.items()
            },
            base_dropout={
                i: float(t.attrs.get("prob", 0.0))
                for i, t in enumerate(tasks)
                if t.op == "dropout"
            },
            copy_weights_back=copy_weights_back,
        )

    def load_compiled_weights(
        self, compiled: dict, weights: dict[str, np.ndarray], *, reset_moments: bool = False
    ) -> None:
        for k, v in weights.items():
            compiled["weights"][k] = np.asarray(v, dtype=np.float32).copy()
        if reset_moments:
            for kind in ("m", "v"):
                for k in compiled["moments"][kind]:
                    compiled["moments"][kind][k].fill(0.0)

    def load_compiled_moments(
        self, compiled: dict, moments: dict[str, dict[str, np.ndarray]]
    ) -> None:
        for kind in ("m", "v"):
            for k in compiled["moments"][kind]:
                if k in moments.get(kind, {}):
                    compiled["moments"][kind][k] = np.asarray(
                        moments[kind][k], dtype=np.float32
                    ).copy()

    def read_compiled_weights(self, compiled: dict) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in compiled["weights"].items()}

    def read_compiled_moments(
        self, compiled: dict, kind: str = "m"
    ) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in compiled["moments"][kind].items()}

    def read_compiled_constant(self, compiled: dict, name: str) -> np.ndarray:
        return compiled["constants"][name].astype(np.float32).copy()

    def read_compiled_view(self, compiled: dict, name: str) -> np.ndarray:
        arr = compiled["last_env"][name]
        return np.asarray(arr, dtype=np.float32).copy()

    def set_compiled_step(self, compiled: dict, step_num: int) -> None:
        for t in compiled["tasks"]:
            if t.op in ("adam_update", "adam_step"):
                t.attrs["step"] = int(step_num)

    def run_compiled_range(
        self,
        compiled: dict,
        start_op: int,
        num_ops: int,
        *,
        download_loss: bool = False,
    ) -> float:
        from ygaraty.runtime.local import execute_plan

        if num_ops <= 0:
            return 0.0
        tasks = compiled["tasks"]
        sub_tasks = tasks[start_op : start_op + num_ops]
        plan = compiled["plan"]
        refs = _state_refs(plan)
        if start_op == 0:
            env = self._build_env(compiled)
        else:
            env = dict(compiled["last_env"])
            env.update(self._build_env(compiled))
        needed = {t.id for t in sub_tasks}
        t0 = time.perf_counter()
        out = execute_plan(sub_tasks, env, list(needed))
        dt = time.perf_counter() - t0
        env.update(out)
        compiled["last_env"] = env
        if plan.loss in env:
            compiled["arena_np"][0] = float(np.asarray(env[plan.loss]).item())
        phase_cb = compiled.get("phase_copy_backs") or {}
        for t in sub_tasks:
            if t.id in phase_cb:
                for src_id, dst_const in phase_cb[t.id]:
                    compiled["constants"][dst_const] = np.asarray(
                        env[src_id], dtype=np.float64
                    ).copy()
        if start_op + num_ops == len(tasks):
            if compiled["copy_weights_back"]:
                for name, pid in plan.parameters.items():
                    if pid in plan.updates and plan.updates[pid] in env:
                        compiled["weights"][name] = np.asarray(
                            env[plan.updates[pid]], dtype=np.float32
                        ).copy()
            for kind in ("m", "v"):
                for name, sid in refs[kind].items():
                    if sid in plan.updates and plan.updates[sid] in env:
                        compiled["moments"][kind][name] = np.asarray(
                            env[plan.updates[sid]], dtype=np.float32
                        ).copy()
            for cname in compiled.get("zero_constants_at_end", ()):
                if cname in compiled["constants"]:
                    compiled["constants"][cname].fill(0.0)
        return dt

    def run_compiled_prefix(self, compiled: dict, num_ops: int) -> float:
        return self.run_compiled_range(
            compiled, 0, num_ops, download_loss=True
        )

    def set_compiled_constant(self, compiled: dict, name: str, arr: np.ndarray) -> None:
        shape = compiled["constants"][name].shape
        compiled["constants"][name] = np.asarray(arr, dtype=np.float64).reshape(shape).copy()

    def set_compiled_tokens(
        self,
        compiled: dict,
        input_ids: np.ndarray,
        target_ids: np.ndarray,
        src_ids: np.ndarray | None = None,
    ) -> None:
        batch: dict[str, np.ndarray] = {
            "tokens": input_ids,
            "targets": target_ids,
        }
        if src_ids is not None:
            batch["src_tokens"] = src_ids
        self.set_compiled_batch(compiled, batch)

    def set_compiled_batch(
        self, compiled: dict, batch: dict[str, np.ndarray]
    ) -> None:
        tasks = compiled["tasks"]
        constants = compiled["constants"]
        for key, arr in batch.items():
            if key in constants:
                self.set_compiled_constant(compiled, key, arr)
        has_named_ids = any(
            t.attrs.get("input_name") for t in tasks if "ids" in t.attrs or "src_ids" in t.attrs
        )
        has_named_tgts = any(
            t.attrs.get("target_name") for t in tasks if "targets" in t.attrs
        )
        for t in tasks:
            if "ids" in t.attrs:
                iname = t.attrs.get("input_name")
                if iname and iname in batch:
                    t.attrs["ids"] = np.asarray(batch[iname], dtype=np.int64).ravel().tolist()
                elif not has_named_ids:
                    for cand in ("tokens", "ids", "input_ids", "tgt_tokens"):
                        if cand in batch:
                            t.attrs["ids"] = np.asarray(batch[cand], dtype=np.int64).ravel().tolist()
                            break
            if "src_ids" in t.attrs:
                iname = t.attrs.get("input_name")
                if iname and iname in batch:
                    t.attrs["src_ids"] = np.asarray(batch[iname], dtype=np.int64).ravel().tolist()
                elif not has_named_ids:
                    for cand in ("src_tokens", "src_ids", "source"):
                        if cand in batch:
                            t.attrs["src_ids"] = np.asarray(batch[cand], dtype=np.int64).ravel().tolist()
                            break
            if "targets" in t.attrs:
                tname = t.attrs.get("target_name")
                raw = None
                if tname and tname in batch:
                    raw = batch[tname]
                elif not has_named_tgts:
                    for cand in ("targets", "labels", "target_ids"):
                        if cand in batch:
                            raw = batch[cand]
                            break
                if raw is not None:
                    vals = np.asarray(raw, dtype=np.int64).ravel().tolist()
                    t.attrs["targets"] = vals
                    if "count" in t.attrs:
                        ignore = t.attrs.get("ignore_index")
                        t.attrs["count"] = max(1, sum(1 for x in vals if x != ignore))

    def set_compiled_lr(self, compiled: dict, lr: float) -> None:
        lr_f = float(lr)
        for t in compiled["tasks"]:
            if t.op in ("adam_update", "adam_step"):
                t.attrs["learning_rate"] = lr_f
            elif t.op == "sgd":
                t.attrs["learning_rate"] = lr_f * float(t.attrs.get("lr_scale", 1.0))

    def set_compiled_dropout(
        self, compiled: dict, *, seed: int = 0, training: bool = True
    ) -> None:
        for idx, base_prob in compiled["base_dropout"].items():
            t = compiled["tasks"][idx]
            t.attrs["prob"] = base_prob if training else 0.0
            t.attrs["seed"] = int(seed)

    def _build_env(self, compiled: dict) -> dict[str, np.ndarray]:
        plan = compiled["plan"]
        refs = _state_refs(plan)
        env = dict(compiled["constants"])
        for name, pid in plan.parameters.items():
            env[pid] = compiled["weights"][name].astype(np.float64)
        for kind in ("m", "v"):
            for name, sid in refs[kind].items():
                env[sid] = compiled["moments"][kind][name].astype(np.float64)
        return env

    def eval_compiled_batch(
        self, compiled: dict, batch: dict[str, np.ndarray]
    ) -> float:
        from ygaraty.runtime.local import execute_plan

        self.set_compiled_batch(compiled, batch)
        self.set_compiled_dropout(compiled, seed=0, training=False)
        env = self._build_env(compiled)
        out = execute_plan(
            compiled["tasks"][: compiled["loss_task_count"]],
            env,
            [compiled["plan"].loss],
        )
        return float(out[compiled["plan"].loss].item())

    def eval_compiled_loss(
        self,
        compiled: dict,
        input_ids: np.ndarray,
        target_ids: np.ndarray,
        src_ids: np.ndarray | None = None,
    ) -> float:
        batch: dict[str, np.ndarray] = {"tokens": input_ids, "targets": target_ids}
        if src_ids is not None:
            batch["src_tokens"] = src_ids
        return self.eval_compiled_batch(compiled, batch)

    def step_compiled(self, compiled: dict, step_num: int) -> tuple[float, float]:
        from ygaraty.runtime.local import execute_plan

        plan = compiled["plan"]
        refs = _state_refs(plan)
        for t in compiled["tasks"]:
            if t.op in ("adam_update", "adam_step"):
                t.attrs["step"] = int(step_num)
        env = self._build_env(compiled)
        targets = [plan.loss, *plan.updates.values()]
        t0 = time.perf_counter()
        out = execute_plan(compiled["tasks"], env, targets)
        dt = time.perf_counter() - t0
        if compiled["copy_weights_back"]:
            for name, pid in plan.parameters.items():
                compiled["weights"][name] = out[plan.updates[pid]].astype(np.float32)
        for kind in ("m", "v"):
            for name, sid in refs[kind].items():
                if sid in plan.updates:
                    compiled["moments"][kind][name] = out[plan.updates[sid]].astype(np.float32)
        return float(out[plan.loss].item()), dt

    def run_round(self, plans, weights, moments):
        """Execute a sequence of StepPlans on CPU, matching NativeTrainingExecutor.run_round."""
        from ygaraty.runtime.local import execute_plan

        t_start = time.perf_counter()
        cur_w = {k: np.asarray(v, dtype=np.float64).copy() for k, v in weights.items()}
        cur_m = {
            kind: {k: np.asarray(v, dtype=np.float64).copy() for k, v in moments[kind].items()}
            for kind in ("m", "v")
        }
        losses: list[float] = []
        total_tasks = 0
        matmul_tasks = 0
        t_exec0 = time.perf_counter()
        for plan in plans:
            refs = _state_refs(plan)
            env = {k: np.asarray(v, dtype=np.float64) for k, v in plan.constants.items()}
            for name, pid in plan.parameters.items():
                env[pid] = cur_w[name]
            for kind in ("m", "v"):
                for name, sid in refs[kind].items():
                    env[sid] = cur_m[kind][name]
            targets = [plan.loss, *plan.updates.values()]
            out = execute_plan(plan.tasks, env, targets)
            losses.append(float(out[plan.loss].item()))
            total_tasks += len(plan.tasks)
            matmul_tasks += sum(1 for t in plan.tasks if t.op == "matmul")
            cur_w = {
                name: out[plan.updates[pid]].astype(np.float64, copy=True)
                for name, pid in plan.parameters.items()
            }
            cur_m = {
                kind: {
                    name: out[plan.updates[sid]].astype(np.float64, copy=True)
                    for name, sid in refs[kind].items()
                    if sid in plan.updates
                }
                for kind in ("m", "v")
            }
        exec_s = time.perf_counter() - t_exec0
        stats = dict(
            device=self.device_name,
            backend=self.backend,
            mixed_precision=False,
            gpu_tasks=0,
            cpu_tasks=total_tasks,
            matmul_tasks=matmul_tasks,
            arena_bytes=0,
            gpu_seconds=exec_s,
            total_seconds=time.perf_counter() - t_start,
        )
        return cur_w, cur_m, losses, stats


def open_training_executor(
    *, backend: str = "auto", mixed_precision: bool = False
) -> NativeTrainingExecutor | CpuStepScheduleExecutor:
    """Open a NativeTrainingExecutor (Metal/Vulkan/HIP) or fall back to CPU."""
    if backend == "cpu":
        return CpuStepScheduleExecutor(mixed_precision=False)
    if backend != "auto":
        return NativeTrainingExecutor(mixed_precision=mixed_precision, backend=backend)
    if is_native_training_available():
        try:
            return NativeTrainingExecutor(mixed_precision=mixed_precision, backend="auto")
        except (RuntimeError, OSError, subprocess.CalledProcessError):
            pass
    return CpuStepScheduleExecutor(mixed_precision=False)


# Backwards-compatible alias for callers importing MetalTrainingExecutor.
MetalTrainingExecutor = NativeTrainingExecutor
