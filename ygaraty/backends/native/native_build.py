"""Auto-detect, build, and cache native Metal / Vulkan Qwen4 stage libraries."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from ..progress import stage

NATIVE_DIR = Path(__file__).resolve().parent

METAL_SOURCES = (
    "qwen4_metal_stage.m",
    "qwen4_metal_stage.metal",
    "qwen4_metal_moe.metal",
    "qwen4_metal_iq_tables.h",
    "qwen4_sampler.h",
    "build_metal_stage.sh",
)

VULKAN_SOURCES = (
    "qwen4_vulkan_stage.c",
    "qwen4_vulkan_stage.comp",
    "qwen4_vk_min.h",
    "qwen4_metal_iq_tables.h",
    "qwen4_sampler.h",
    "build_vulkan_stage.sh",
)


@dataclass(frozen=True, slots=True)
class NativeStageArtifact:
    backend: str  # "metal" | "vulkan"
    library: Path
    shader_dir: Path


def default_cache_root() -> Path:
    env = os.environ.get("YGARATY_NATIVE_CACHE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache" / "ygaraty" / "native").resolve()


def source_digest(names: tuple[str, ...], root: Path = NATIVE_DIR) -> str:
    h = hashlib.sha256()
    for name in names:
        p = root / name
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        if p.is_file():
            h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def _has_metal_toolchain() -> bool:
    return (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and shutil.which("clang") is not None
    )


def _has_vulkan_toolchain() -> bool:
    return (
        platform.system() == "Linux"
        and shutil.which("glslc") is not None
        and shutil.which("gcc") is not None
    )


def detect_backend(requested: str = "auto") -> str:
    """Resolve 'auto' to 'metal', 'vulkan', or 'webgpu'."""
    req = (requested or "auto").lower()
    if req in ("webgpu", "c-wgpu", "wgpu"):
        return "webgpu"
    if req == "metal":
        return "metal"
    if req == "vulkan":
        return "vulkan"
    if req != "auto":
        raise ValueError(
            f"Unsupported --backend {requested!r} "
            "(choose auto, metal, vulkan, or webgpu)"
        )
    if os.environ.get("YGARATY_QWEN4_METAL_STAGE") and platform.system() == "Darwin":
        return "metal"
    if os.environ.get("YGARATY_QWEN4_VULKAN_STAGE") and platform.system() == "Linux":
        return "vulkan"
    if _has_metal_toolchain():
        return "metal"
    if _has_vulkan_toolchain():
        return "vulkan"
    return "webgpu"


def find_c_webgpu_library() -> Path | None:
    """Locate an installed libygaraty.{dylib,so} if present."""
    ext = "dylib" if platform.system() == "Darwin" else "so"
    candidates = []
    if env := os.environ.get("YGARATY_NATIVE_LIBRARY"):
        candidates.append(Path(env).expanduser())
    candidates.extend(
        [
            Path.home() / ".local" / "share" / "ygaraty" / "native" / f"libygaraty.{ext}",
            default_cache_root() / f"libygaraty.{ext}",
            NATIVE_DIR / f"libygaraty.{ext}",
        ]
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def ensure_native_stage(
    backend: str = "auto",
    cache_root: Path | None = None,
    quiet: bool = False,
) -> NativeStageArtifact | None:
    """Return a ready-to-dlopen native Metal or Vulkan stage library.

    Compiles and caches under ~/.cache/ygaraty/native/<backend>-<hash>/ on
    first use. Returns None when falling back to WebGPU.
    """
    resolved = detect_backend(backend)
    if resolved == "webgpu":
        return None

    if resolved == "metal":
        if env := os.environ.get("YGARATY_QWEN4_METAL_STAGE"):
            p = Path(env).expanduser().resolve()
            if p.is_file():
                return NativeStageArtifact("metal", p, NATIVE_DIR)
        if not _has_metal_toolchain():
            if backend == "metal":
                raise ValueError(
                    "Native Metal stage requires Apple Silicon macOS with clang"
                )
            return None
        digest = source_digest(METAL_SOURCES)
        root = (cache_root or default_cache_root()) / f"metal-{digest}"
        lib = root / "libqwen4_metal_stage.dylib"
        if lib.is_file():
            stage("Engine", "Reusing cached Metal library", quiet=quiet)
            return NativeStageArtifact("metal", lib, NATIVE_DIR)
        root.parent.mkdir(parents=True, exist_ok=True)
        if not quiet:
            stage("Engine", "Compiling native Metal library")
        tmp = Path(tempfile.mkdtemp(prefix="yg-metal-build-", dir=root.parent))
        try:
            subprocess.run(
                ["bash", str(NATIVE_DIR / "build_metal_stage.sh"), str(tmp)],
                check=True,
                stdout=subprocess.DEVNULL if quiet else None,
            )
            if root.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                tmp.rename(root)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            if backend == "metal":
                raise
            return None
        return NativeStageArtifact("metal", lib, NATIVE_DIR)

    if resolved == "vulkan":
        if env := os.environ.get("YGARATY_QWEN4_VULKAN_STAGE"):
            p = Path(env).expanduser().resolve()
            spv = Path(
                os.environ.get("YGARATY_QWEN4_VULKAN_SPV_DIR")
                or (p.parent / "spv")
            ).resolve()
            if p.is_file() and spv.is_dir():
                return NativeStageArtifact("vulkan", p, spv)
        if not _has_vulkan_toolchain():
            if backend == "vulkan":
                raise ValueError(
                    "Native Vulkan stage requires Linux with glslc, gcc, and libvulkan"
                )
            return None
        digest = source_digest(VULKAN_SOURCES)
        root = (cache_root or default_cache_root()) / f"vulkan-{digest}"
        lib = root / "libqwen4_vulkan_stage.so"
        spv = root / "spv"
        if lib.is_file() and spv.is_dir():
            stage("Engine", "Reusing cached Vulkan library", quiet=quiet)
            return NativeStageArtifact("vulkan", lib, spv)
        root.parent.mkdir(parents=True, exist_ok=True)
        if not quiet:
            stage("Engine", "Compiling native Vulkan library")
        tmp = Path(tempfile.mkdtemp(prefix="yg-vulkan-build-", dir=root.parent))
        try:
            subprocess.run(
                ["bash", str(NATIVE_DIR / "build_vulkan_stage.sh"), str(tmp)],
                check=True,
                stdout=subprocess.DEVNULL if quiet else None,
            )
            if root.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                tmp.rename(root)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            if backend == "vulkan":
                raise
            return None
        return NativeStageArtifact("vulkan", lib, spv)

    return None


def ensure_agent_binary(
    *, backend: str = "auto", cache_root: Path | None = None, quiet: bool = False
) -> Path | None:
    """Build and cache the unified `ygaraty-agent` C binary (Metal or Vulkan).

    Backed by the shared `yg_gpu_*` runtime (`gpu_runtime_metal.m` /
    `gpu_runtime_vulkan.c`), replacing model-specific worker binaries such as
    `qwen4_worker.c`.
    """
    resolved = detect_backend(backend)
    agent_dir = NATIVE_DIR / "agent"
    if resolved == "metal":
        script = agent_dir / "build_packed_metal.sh"
        sources = (
            "gpu_runtime.h",
            "gpu_runtime_metal.m",
            "stage_commands.h",
            "agent/agent.c",
            "agent/packed_metal.m",
            "agent/build_packed_metal.sh",
        )
    elif resolved == "vulkan":
        script = agent_dir / "build_vulkan.sh"
        sources = (
            "gpu_runtime.h",
            "gpu_runtime_vulkan.h",
            "gpu_runtime_vulkan.c",
            "stage_commands.h",
            "agent/agent.c",
            "agent/vulkan_device.cpp",
            "agent/build_vulkan.sh",
        )
    else:
        return None
    if not script.is_file() or not shutil.which("pkg-config"):
        return None
    base = cache_root or default_cache_root()
    digest = source_digest(sources)
    out_dir = base / f"ygaraty-agent-{resolved}-{platform.machine()}-{digest}"
    binary = out_dir / "ygaraty-agent"
    if binary.is_file():
        stage("Agent", f"Reusing cached ygaraty-agent ({resolved})", quiet=quiet)
        return binary
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="yg-agent-build-", dir=out_dir.parent))
    try:
        subprocess.run(
            ["sh", str(script), str(tmp / "ygaraty-agent")],
            check=True,
            stdout=subprocess.DEVNULL if quiet else None,
            stderr=subprocess.DEVNULL if quiet else None,
        )
        if out_dir.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            tmp.rename(out_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    return binary if binary.is_file() else None


def ensure_qwen4_worker_binary(
    *, cache_root: Path | None = None, quiet: bool = False
) -> Path | None:
    """[Legacy] Build and cache the Qwen4-specific C contributor binary.

    Prefer ``ensure_agent_binary()`` for new StageIR v2 workloads.
    """
    agent_dir = NATIVE_DIR / "agent"
    src = agent_dir / "qwen4_worker.c"
    script = agent_dir / "build_qwen4_worker.sh"
    if not src.is_file() or not script.is_file():
        return None
    if not shutil.which("pkg-config") or not (shutil.which("cc") or shutil.which("clang")):
        return None
    base = cache_root or default_cache_root()
    digest = source_digest(
        ("agent/qwen4_worker.c", "agent/build_qwen4_worker.sh"),
    )
    out_dir = base / f"qwen4-worker-{platform.system().lower()}-{platform.machine()}-{digest}"
    binary = out_dir / "ygaraty-qwen4-worker"
    if binary.is_file():
        stage("Worker", "Reusing cached contributor", quiet=quiet)
        return binary
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(
            f"Building zero-Python C contributor ({digest}) -> {binary} ...",
            file=sys.stderr,
            flush=True,
        )
    tmp = Path(tempfile.mkdtemp(prefix="yg-worker-build-", dir=out_dir.parent))
    try:
        subprocess.run(
            ["sh", str(script), str(tmp / "ygaraty-qwen4-worker")],
            check=True,
            stdout=subprocess.DEVNULL if quiet else None,
            stderr=subprocess.DEVNULL if quiet else None,
        )
        if out_dir.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            tmp.rename(out_dir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        return None
    return binary if binary.is_file() else None


_PACKED_METAL_LOCK = threading.Lock()
_CACHED_PACKED_METAL: ctypes.CDLL | None = None
_PACKED_VULKAN_LOCK = threading.Lock()
_CACHED_PACKED_VULKAN: ctypes.CDLL | None = None


def _bind_common_yg_api(lib: ctypes.CDLL) -> None:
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


def load_packed_metal_lib() -> ctypes.CDLL:
    """Compile (cached) and load `libygaraty_packed_metal.dylib` from `packed_metal.m`."""
    global _CACHED_PACKED_METAL
    if _CACHED_PACKED_METAL is not None:
        return _CACHED_PACKED_METAL
    if platform.system() != "Darwin":
        raise RuntimeError(
            "libygaraty_packed_metal.dylib is only supported on macOS Apple Silicon"
        )
    with _PACKED_METAL_LOCK:
        if _CACHED_PACKED_METAL is not None:
            return _CACHED_PACKED_METAL
        src = NATIVE_DIR / "agent" / "packed_metal.m"
        rt_src = NATIVE_DIR / "gpu_runtime_metal.m"
        rt_hdr = NATIVE_DIR / "gpu_runtime.h"
        h_obj = hashlib.sha256()
        for p in (rt_hdr, rt_src, src):
            h_obj.update(p.read_bytes())
        h = h_obj.hexdigest()[:16]
        dylib = (
            default_cache_root()
            / f"packed-metal-{h}"
            / "libygaraty_packed_metal.dylib"
        )
        if not dylib.is_file():
            dylib.parent.mkdir(parents=True, exist_ok=True)
            tmp = dylib.with_suffix(".tmp.dylib")
            cmd = [
                "clang",
                "-O2",
                "-shared",
                "-fPIC",
                "-fobjc-arc",
                f"-I{NATIVE_DIR}",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                str(rt_src),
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
        _bind_common_yg_api(lib)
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
        _CACHED_PACKED_METAL = lib
        return lib


def load_packed_vulkan_lib() -> ctypes.CDLL:
    """Compile (cached) and load `libygaraty_packed_vulkan.so` from `vulkan_device.cpp`."""
    global _CACHED_PACKED_VULKAN
    if _CACHED_PACKED_VULKAN is not None:
        return _CACHED_PACKED_VULKAN
    with _PACKED_VULKAN_LOCK:
        if _CACHED_PACKED_VULKAN is not None:
            return _CACHED_PACKED_VULKAN
        src = NATIVE_DIR / "agent" / "vulkan_device.cpp"
        rt_src = NATIVE_DIR / "gpu_runtime_vulkan.c"
        rt_hdr = NATIVE_DIR / "gpu_runtime.h"
        vk_hdr = NATIVE_DIR / "gpu_runtime_vulkan.h"
        h_obj = hashlib.sha256()
        for p in (rt_hdr, vk_hdr, rt_src, src):
            h_obj.update(p.read_bytes())
        h = h_obj.hexdigest()[:16]
        so_path = (
            default_cache_root()
            / f"packed-vulkan-{h}"
            / "libygaraty_packed_vulkan.so"
        )
        if not so_path.is_file():
            so_path.parent.mkdir(parents=True, exist_ok=True)
            rt_obj = so_path.with_suffix(".rt.o")
            tmp = so_path.with_suffix(".tmp.so")
            cc_res = subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    "-fPIC",
                    f"-I{NATIVE_DIR}",
                    "-c",
                    str(rt_src),
                    "-o",
                    str(rt_obj),
                ],
                capture_output=True,
                text=True,
            )
            if cc_res.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile gpu_runtime_vulkan.c: {cc_res.stderr.strip()}"
                )
            cmd = [
                "c++",
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-Wno-missing-field-initializers",
                "-pthread",
                f"-I{NATIVE_DIR}",
                str(rt_obj),
                str(src),
                "-lvulkan",
                "-ldl",
                "-o",
                str(tmp),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            rt_obj.unlink(missing_ok=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to build libygaraty_packed_vulkan.so: {res.stderr.strip()}"
                )
            tmp.replace(so_path)

        lib = ctypes.CDLL(str(so_path))
        _bind_common_yg_api(lib)
        lib.yg_spirv.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.yg_spirv.restype = ctypes.c_uint32
        _CACHED_PACKED_VULKAN = lib
        return lib
