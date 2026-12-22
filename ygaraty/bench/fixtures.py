"""Deterministic benchmark fixtures and registry for kernels and vision stages."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class KernelLaunchSpec:
    """Concrete Metal kernel launch specification built by a fixture."""

    metal_source: str
    entry: str
    threads: tuple[int, int, int]
    grid: tuple[int, int, int]
    buffers: tuple[np.ndarray, ...]
    push_words: tuple[int, ...]
    bytes_moved: int
    flops: int


@dataclass(frozen=True)
class BenchFixture:
    """Named, versioned, reproducible benchmark fixture."""

    name: str
    suite: str  # "kernels" | "vision"
    kernel_id: str
    description: str
    tags: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)
    builder: Callable[[], KernelLaunchSpec] | None = None


FIXTURE_REGISTRY: dict[str, BenchFixture] = {}


def register_fixture(fixture: BenchFixture) -> BenchFixture:
    """Register a benchmark fixture by name."""
    if fixture.name in FIXTURE_REGISTRY:
        raise ValueError(f"Duplicate benchmark fixture: {fixture.name!r}")
    FIXTURE_REGISTRY[fixture.name] = fixture
    return fixture


def get_fixture(name: str) -> BenchFixture:
    if name not in FIXTURE_REGISTRY:
        available = ", ".join(sorted(FIXTURE_REGISTRY))
        raise KeyError(f"Unknown benchmark fixture {name!r}. Available: {available}")
    return FIXTURE_REGISTRY[name]


def list_fixtures(*, suite: str | None = None, kernel_id: str | None = None) -> list[BenchFixture]:
    out = list(FIXTURE_REGISTRY.values())
    if suite is not None:
        out = [f for f in out if f.suite == suite]
    if kernel_id is not None:
        out = [f for f in out if f.kernel_id == kernel_id]
    return out


def make_deterministic_png(width: int, height: int, *, seed: int = 42) -> bytes:
    """Create a reproducible synthetic RGB PNG without external image libraries."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 255, width, dtype=np.uint8)
    ys = np.linspace(0, 255, height, dtype=np.uint8)
    r = np.broadcast_to(xs[None, :], (height, width))
    g = np.broadcast_to(ys[:, None], (height, width))
    b = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    rgb = np.stack([r, g, b], axis=-1)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=1))
        + _chunk(b"IEND", b"")
    )


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# Decode Q4_K / Q6_K matvec roofline fixtures (bandwidth-bound)
# ---------------------------------------------------------------------------

def _make_valid_kquant_weights(kind: str, out_dim: int, in_dim: int, seed: int) -> np.ndarray:
    """Build synthetic Q4_K/Q6_K weight blocks with valid FP16 scales (no NaN/Inf/subnormals)."""
    rng = np.random.default_rng(seed)
    n_blocks = out_dim * (in_dim // 256)
    block_bytes = 144 if kind == "q4k" else 210
    raw = rng.integers(0, 256, size=(n_blocks, block_bytes), dtype=np.uint8)
    # Set valid FP16 scale(s) (~0.015625 = 0x2400) so hardware never hits NaN/Inf/subnormal traps.
    if kind == "q4k":
        raw[:, 0] = 0x00
        raw[:, 1] = 0x24
        raw[:, 2] = 0x00
        raw[:, 3] = 0x20
    else:  # q6k: FP16 d is at bytes 208..209
        raw[:, 208] = 0x00
        raw[:, 209] = 0x24
    return raw.reshape(-1)


def _make_down_res_builder(kind: str, out_dim: int, in_dim: int, seed: int = 7) -> Callable[[], KernelLaunchSpec]:
    def _build() -> KernelLaunchSpec:
        rng = np.random.default_rng(seed)
        weights = _make_valid_kquant_weights(kind, out_dim, in_dim, seed)
        x = rng.standard_normal(in_dim, dtype=np.float32) * 0.1
        residual = np.zeros(out_dim, dtype=np.float32)
        bytes_moved = int(weights.nbytes + x.nbytes + residual.nbytes * 2)
        flops = int(2 * out_dim * in_dim)
        return KernelLaunchSpec(
            metal_source="decode_q4k_q6k_down_res.metal",
            entry=f"{kind}_down_res",
            threads=(128, 1, 1),
            grid=(_ceildiv(out_dim, 8), 1, 1),
            buffers=(weights, x, residual),
            push_words=(0, in_dim, out_dim, in_dim),
            bytes_moved=bytes_moved,
            flops=flops,
        )

    return _build


def _make_prefill_q4k_builder(tokens: int, out_dim: int, in_dim: int, seed: int = 11) -> Callable[[], KernelLaunchSpec]:
    def _build() -> KernelLaunchSpec:
        rng = np.random.default_rng(seed)
        row_bytes = (in_dim // 256) * 144
        weights = _make_valid_kquant_weights("q4k", out_dim, in_dim, seed)
        x = rng.standard_normal((tokens, in_dim), dtype=np.float32) * 0.1
        out = np.zeros((tokens, out_dim), dtype=np.float32)
        bytes_moved = int(weights.nbytes + x.nbytes + out.nbytes)
        flops = int(2 * tokens * out_dim * in_dim)
        return KernelLaunchSpec(
            metal_source="qwen35_prefill_q4k.metal",
            entry="q35_prefill_q4k",
            threads=(128, 1, 1),
            grid=(out_dim, 1, 1),
            buffers=(weights, x, out),
            push_words=(out_dim, in_dim, row_bytes, tokens, 0, 0, 0, 0),
            bytes_moved=bytes_moved,
            flops=flops,
        )

    return _build


# ---------------------------------------------------------------------------
# Vision kernel fixtures (qwen_vision.metal)
# ---------------------------------------------------------------------------

def _make_vision_bf16_gemm_builder(rows: int, out_dim: int, in_dim: int, seed: int = 19) -> Callable[[], KernelLaunchSpec]:
    def _build() -> KernelLaunchSpec:
        rng = np.random.default_rng(seed)
        w_f32 = rng.standard_normal((out_dim, in_dim), dtype=np.float32) * 0.05
        w_bf16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
        x = rng.standard_normal((rows, in_dim), dtype=np.float32) * 0.1
        bias = np.zeros(out_dim, dtype=np.float32)
        out = np.zeros((rows, out_dim), dtype=np.float32)
        bytes_moved = int(w_bf16.nbytes + x.nbytes + bias.nbytes + out.nbytes)
        flops = int(2 * rows * out_dim * in_dim)
        return KernelLaunchSpec(
            metal_source="qwen_vision.metal",
            entry="vision_bf16_gemm",
            threads=(128, 1, 1),
            grid=(_ceildiv(out_dim, 32), _ceildiv(rows, 32), 1),
            buffers=(w_bf16, x, bias, out),
            push_words=(rows, out_dim, in_dim, 2),
            bytes_moved=bytes_moved,
            flops=flops,
        )

    return _build


def _make_vision_bidir_attn_builder(n_patches: int, heads: int = 16, head_dim: int = 64, seed: int = 23) -> Callable[[], KernelLaunchSpec]:
    def _build() -> KernelLaunchSpec:
        rng = np.random.default_rng(seed)
        qkv = rng.standard_normal((n_patches, 3, heads, head_dim), dtype=np.float32) * 0.1
        out = np.zeros((n_patches, heads, head_dim), dtype=np.float32)
        scale = 1.0 / float(head_dim ** 0.5)
        bytes_moved = int(qkv.nbytes + out.nbytes)
        # QK^T + AV = 4 * heads * n_patches^2 * head_dim
        flops = int(4 * heads * n_patches * n_patches * head_dim)
        return KernelLaunchSpec(
            metal_source="qwen_vision.metal",
            entry="vision_bidir_attn",
            threads=(128, 1, 1),
            grid=(heads, _ceildiv(n_patches, 32), 1),
            buffers=(qkv, out),
            push_words=(n_patches, heads, head_dim, _f32_to_u32(scale)),
            bytes_moved=bytes_moved,
            flops=flops,
        )

    return _build


def _make_vision_layernorm_builder(rows: int, dim: int, seed: int = 29) -> Callable[[], KernelLaunchSpec]:
    def _build() -> KernelLaunchSpec:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((rows, dim), dtype=np.float32)
        w = np.ones(dim, dtype=np.float32)
        b = np.zeros(dim, dtype=np.float32)
        out = np.zeros((rows, dim), dtype=np.float32)
        bytes_moved = int(x.nbytes + w.nbytes + b.nbytes + out.nbytes)
        flops = int(6 * rows * dim)
        return KernelLaunchSpec(
            metal_source="qwen_vision.metal",
            entry="vision_layernorm",
            threads=(256, 1, 1),
            grid=(rows, 1, 1),
            buffers=(x, w, b, out),
            push_words=(rows, dim, 2, _f32_to_u32(1e-6)),
            bytes_moved=bytes_moved,
            flops=flops,
        )

    return _build


def _make_vision_gelu_builder(rows: int, dim: int, seed: int = 31) -> Callable[[], KernelLaunchSpec]:
    def _build() -> KernelLaunchSpec:
        rng = np.random.default_rng(seed)
        total = rows * dim
        x = rng.standard_normal(total, dtype=np.float32)
        bytes_moved = int(x.nbytes * 2)
        flops = int(8 * total)
        return KernelLaunchSpec(
            metal_source="qwen_vision.metal",
            entry="vision_gelu",
            threads=(256, 1, 1),
            grid=(_ceildiv(total, 256), 1, 1),
            buffers=(x,),
            push_words=(total, 0, 0, 0),
            bytes_moved=bytes_moved,
            flops=flops,
        )

    return _build


def _make_vision_2d_rope_builder(grid_h: int, grid_w: int, heads: int = 16, head_dim: int = 64, seed: int = 37) -> Callable[[], KernelLaunchSpec]:
    def _build() -> KernelLaunchSpec:
        rng = np.random.default_rng(seed)
        n_patches = grid_h * grid_w
        qkv = rng.standard_normal((n_patches, 3, heads, head_dim), dtype=np.float32) * 0.1
        bytes_moved = int((2 * n_patches * heads * head_dim * 4) * 2)
        flops = int(12 * n_patches * heads * (head_dim // 2))
        return KernelLaunchSpec(
            metal_source="qwen_vision.metal",
            entry="vision_2d_rope",
            threads=(head_dim // 2, 1, 1),
            grid=(2 * heads, n_patches, 1),
            buffers=(qkv,),
            push_words=(grid_h, grid_w, 2, heads, head_dim, _f32_to_u32(10000.0), 0, 0),
            bytes_moved=bytes_moved,
            flops=flops,
        )

    return _build


# ---------------------------------------------------------------------------
# Built-in canonical fixtures
# ---------------------------------------------------------------------------

for _fx in (
    BenchFixture(
        name="gemv_q4k_2560x9216",
        suite="kernels",
        kernel_id="q4k_down_res",
        description="Qwen3.5-4B / S5-nano FFN down Q4_K decode matvec [2560, 9216]",
        tags=("decode", "q4k", "bandwidth", "qwen35-4b"),
        params={"out_dim": 2560, "in_dim": 9216},
        builder=_make_down_res_builder("q4k", 2560, 9216),
    ),
    BenchFixture(
        name="gemv_q4k_4096x12288",
        suite="kernels",
        kernel_id="q4k_down_res",
        description="Qwen3.5-9B FFN down Q4_K decode matvec [4096, 12288]",
        tags=("decode", "q4k", "bandwidth", "qwen35-9b"),
        params={"out_dim": 4096, "in_dim": 12288},
        builder=_make_down_res_builder("q4k", 4096, 12288),
    ),
    BenchFixture(
        name="gemv_q6k_2048x6144",
        suite="kernels",
        kernel_id="q6k_down_res",
        description="Qwen3.5-2B FFN down Q6_K decode matvec [2048, 6144]",
        tags=("decode", "q6k", "bandwidth", "qwen35-2b"),
        params={"out_dim": 2048, "in_dim": 6144},
        builder=_make_down_res_builder("q6k", 2048, 6144),
    ),
    BenchFixture(
        name="prefill_q4k_16x2560",
        suite="kernels",
        kernel_id="q35_prefill_q4k",
        description="Qwen3.5-4B Q4_K prefill projection [16, 2560] x [2560, 2560]",
        tags=("prefill", "q4k", "qwen35-4b"),
        params={"tokens": 16, "out_dim": 2560, "in_dim": 2560},
        builder=_make_prefill_q4k_builder(16, 2560, 2560),
    ),
    BenchFixture(
        name="vision_bf16_gemm_64",
        suite="kernels",
        kernel_id="vision_bf16_gemm",
        description="ViT FFN up BF16 GEMM [64, 1024] x [4096, 1024] (128x128 image)",
        tags=("vision", "bf16", "gemm"),
        params={"rows": 64, "out_dim": 4096, "in_dim": 1024},
        builder=_make_vision_bf16_gemm_builder(64, 4096, 1024),
    ),
    BenchFixture(
        name="vision_bf16_gemm_256",
        suite="kernels",
        kernel_id="vision_bf16_gemm",
        description="ViT FFN up BF16 GEMM [256, 1024] x [4096, 1024] (256x256 image)",
        tags=("vision", "bf16", "gemm"),
        params={"rows": 256, "out_dim": 4096, "in_dim": 1024},
        builder=_make_vision_bf16_gemm_builder(256, 4096, 1024),
    ),
    BenchFixture(
        name="vision_bf16_gemm_1024",
        suite="kernels",
        kernel_id="vision_bf16_gemm",
        description="ViT FFN up BF16 GEMM [1024, 1024] x [4096, 1024] (512x512 image)",
        tags=("vision", "bf16", "gemm"),
        params={"rows": 1024, "out_dim": 4096, "in_dim": 1024},
        builder=_make_vision_bf16_gemm_builder(1024, 4096, 1024),
    ),
    BenchFixture(
        name="vision_bidir_attn_64",
        suite="kernels",
        kernel_id="vision_bidir_attn",
        description="ViT bidirectional attention N=64, 16H x 64d (128x128 image)",
        tags=("vision", "attention"),
        params={"n_patches": 64, "heads": 16, "head_dim": 64},
        builder=_make_vision_bidir_attn_builder(64, 16, 64),
    ),
    BenchFixture(
        name="vision_bidir_attn_256",
        suite="kernels",
        kernel_id="vision_bidir_attn",
        description="ViT bidirectional attention N=256, 16H x 64d (256x256 image)",
        tags=("vision", "attention"),
        params={"n_patches": 256, "heads": 16, "head_dim": 64},
        builder=_make_vision_bidir_attn_builder(256, 16, 64),
    ),
    BenchFixture(
        name="vision_bidir_attn_1024",
        suite="kernels",
        kernel_id="vision_bidir_attn",
        description="ViT bidirectional attention N=1024, 16H x 64d (512x512 image)",
        tags=("vision", "attention"),
        params={"n_patches": 1024, "heads": 16, "head_dim": 64},
        builder=_make_vision_bidir_attn_builder(1024, 16, 64),
    ),
    BenchFixture(
        name="vision_layernorm_1024",
        suite="kernels",
        kernel_id="vision_layernorm",
        description="ViT LayerNorm [1024, 1024]",
        tags=("vision", "norm"),
        params={"rows": 1024, "dim": 1024},
        builder=_make_vision_layernorm_builder(1024, 1024),
    ),
    BenchFixture(
        name="vision_gelu_1024",
        suite="kernels",
        kernel_id="vision_gelu",
        description="ViT GELU [1024, 4096]",
        tags=("vision", "activation"),
        params={"rows": 1024, "dim": 4096},
        builder=_make_vision_gelu_builder(1024, 4096),
    ),
    BenchFixture(
        name="vision_2d_rope_256",
        suite="kernels",
        kernel_id="vision_2d_rope",
        description="ViT 2D NEOX RoPE 16x16 grid, 16H x 64d",
        tags=("vision", "rope"),
        params={"grid_h": 16, "grid_w": 16, "heads": 16, "head_dim": 64},
        builder=_make_vision_2d_rope_builder(16, 16, 16, 64),
    ),
    BenchFixture(
        name="vision_128x128",
        suite="vision",
        kernel_id="qwen_vision_stage",
        description="Full NativeMetalVisionEncoder stage on 128x128 PNG (64 patches -> 16 tokens)",
        tags=("vision", "stage"),
        params={"width": 128, "height": 128},
    ),
    BenchFixture(
        name="vision_384x384",
        suite="vision",
        kernel_id="qwen_vision_stage",
        description="Full NativeMetalVisionEncoder stage on 384x384 PNG (576 patches -> 144 tokens)",
        tags=("vision", "stage"),
        params={"width": 384, "height": 384},
    ),
    BenchFixture(
        name="vision_640x480",
        suite="vision",
        kernel_id="qwen_vision_stage",
        description="Full NativeMetalVisionEncoder stage on 640x480 PNG (1200 patches -> 300 tokens)",
        tags=("vision", "stage"),
        params={"width": 640, "height": 480},
    ),
):
    register_fixture(_fx)
