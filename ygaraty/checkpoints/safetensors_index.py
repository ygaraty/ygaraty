"""Lightweight sharded `.safetensors` header inspector and NVFP4 helpers.

Parses only the 8-byte length prefix + JSON header of each `.safetensors` shard
(no PyTorch or `safetensors` package required), exposing absolute file offsets
and byte lengths compatible with Ygaraty's StageImageV2 direct file-slice
buffers and native Metal/Vulkan agents.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Exact FP4 E2M1 lookup table (4-bit nibble 0..15, sign bit 3, 2-bit exp, 1-bit mant).
FP4_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def _build_fp8_e4m3fn_lut() -> np.ndarray:
    """Build exact 256-entry FP8 E4M3FN -> float32 lookup table."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            lut[b] = np.nan
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3FN_LUT = _build_fp8_e4m3fn_lut()


@dataclass(frozen=True)
class SafetensorsTensor:
    """Descriptor for one tensor inside a single-file or sharded safetensors checkpoint."""

    name: str
    shard: int
    path: str
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class SafetensorsCheckpoint:
    """Parsed metadata + tensor table for a local safetensors checkpoint directory."""

    root: Path
    paths: tuple[Path, ...]
    config: dict[str, Any]
    quant_config: dict[str, Any]
    tensors: dict[str, SafetensorsTensor]


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read `(data_base_offset, header_dict)` from a `.safetensors` file."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {header_len} in {path}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return 8 + header_len, header


def resolve_safetensors_dir(path: str | Path) -> Path:
    """Resolve a checkpoint directory from a directory, index.json, or shard path."""
    p = Path(path).expanduser().resolve()
    if p.is_file():
        return p.parent
    if p.is_dir():
        return p
    raise FileNotFoundError(f"Safetensors checkpoint path not found: {p}")


def is_safetensors_checkpoint(path: str | Path) -> bool:
    """Return True if `path` points to a safetensors model directory or shard."""
    p = Path(path).expanduser()
    if p.is_file():
        if p.suffix == ".safetensors" or p.name == "model.safetensors.index.json":
            return (p.parent / "config.json").is_file()
        return False
    if not p.is_dir():
        return False
    if not (p / "config.json").is_file():
        return False
    return (
        (p / "model.safetensors.index.json").is_file()
        or (p / "model.safetensors").is_file()
        or any(p.glob("model-*.safetensors"))
    )


def read_safetensors_dir(path: str | Path) -> SafetensorsCheckpoint:
    """Inspect a local single-file or sharded `.safetensors` checkpoint."""
    root = resolve_safetensors_dir(path)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {root}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    hf_quant_path = root / "hf_quant_config.json"
    if hf_quant_path.is_file():
        quant_config = json.loads(hf_quant_path.read_text(encoding="utf-8"))
    else:
        quant_config = config.get("quantization_config") or {}

    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data.get("weight_map") or {}
        shard_names = sorted(set(weight_map.values()))
        paths = tuple((root / name).resolve() for name in shard_names)
    elif (root / "model.safetensors").is_file():
        paths = ((root / "model.safetensors").resolve(),)
    else:
        shards = sorted(root.glob("model-*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {root}")
        paths = tuple(s.resolve() for s in shards)

    tensors: dict[str, SafetensorsTensor] = {}
    for shard_idx, shard_path in enumerate(paths):
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
        base_off, hdr = read_safetensors_header(shard_path)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            nbytes = int(end) - int(start)
            tensors[name] = SafetensorsTensor(
                name=name,
                shard=shard_idx,
                path=shard_path.name,
                offset=base_off + int(start),
                nbytes=nbytes,
                shape=tuple(int(d) for d in meta["shape"]),
                dtype=str(meta["dtype"]),
            )

    return SafetensorsCheckpoint(
        root=root,
        paths=paths,
        config=config,
        quant_config=quant_config,
        tensors=tensors,
    )


def dequantize_nvfp4_numpy(
    weight_u8: np.ndarray,
    weight_scale_u8: np.ndarray,
    weight_scale_2: float | np.ndarray,
) -> np.ndarray:
    """Reference CPU dequantization of ModelOpt NVFP4 (`FP4 E2M1` + `FP8 E4M3FN` + `F32`).

    Args:
        weight_u8: Packed uint8 array of shape `(..., K // 2)` where low nibble is
            element `2*i` and high nibble is element `2*i + 1`.
        weight_scale_u8: Raw uint8 bytes of `F8_E4M3` block scales of shape `(..., K // 16)`.
        weight_scale_2: Scalar per-tensor float32 scale (`amax / 2688.0`).
    """
    w_u8 = np.asarray(weight_u8, dtype=np.uint8)
    s_u8 = np.asarray(weight_scale_u8, dtype=np.uint8)
    s2 = float(np.asarray(weight_scale_2, dtype=np.float32).reshape(-1)[0])

    lo = FP4_E2M1_LUT[w_u8 & 0x0F]
    hi = FP4_E2M1_LUT[(w_u8 >> 4) & 0x0F]
    unpacked = np.empty((*w_u8.shape[:-1], w_u8.shape[-1] * 2), dtype=np.float32)
    unpacked[..., 0::2] = lo
    unpacked[..., 1::2] = hi

    scales = FP8_E4M3FN_LUT[s_u8] * s2
    scales_expanded = np.repeat(scales, 16, axis=-1)
    return unpacked * scales_expanded


def _float32_to_fp8_e4m3fn(vals: np.ndarray) -> np.ndarray:
    """Quantize non-negative float32 block scales to nearest FP8 E4M3FN byte."""
    v = np.clip(np.asarray(vals, dtype=np.float32), 0.0, 448.0)
    # Valid positive E4M3FN codes are 0..126 (127 is NaN).
    pos_lut = FP8_E4M3FN_LUT[:127]
    idx = np.abs(v[..., None] - pos_lut).argmin(axis=-1)
    return idx.astype(np.uint8)


def quantize_nvfp4_numpy(
    weight_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize a 2D float32 weight matrix `(rows, K)` (K % 16 == 0) to ModelOpt NVFP4.

    Returns `(weight_u8 [rows, K//2], weight_scale_u8 [rows, K//16], weight_scale_2 [1])`.
    """
    w = np.asarray(weight_f32, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % 16) != 0:
        raise ValueError(f"NVFP4 requires 2D weight with K % 16 == 0, got {w.shape}")
    rows, cols = w.shape
    amax = float(np.max(np.abs(w))) if w.size else 0.0
    s2 = np.float32(max(amax, 1e-12) / 2688.0)

    blocks = w.reshape(rows, cols // 16, 16)
    blk_amax = np.max(np.abs(blocks), axis=-1)
    raw_scale = np.where(blk_amax > 0.0, (blk_amax / 6.0) / float(s2), 0.0)
    scale_u8 = _float32_to_fp8_e4m3fn(raw_scale)
    eff_scale = FP8_E4M3FN_LUT[scale_u8] * float(s2)

    safe_scale = np.where(eff_scale > 0.0, eff_scale, 1.0)[..., None]
    normed = blocks / safe_scale

    # Nearest E2M1 code per element (0..15).
    # Positive magnitudes are indices 0..7; negative magnitudes use 8..15.
    mag_lut = FP4_E2M1_LUT[:8]
    abs_n = np.abs(normed)
    mag_idx = np.abs(abs_n[..., None] - mag_lut).argmin(axis=-1).astype(np.uint8)
    sign_bit = (normed < 0.0).astype(np.uint8) << 3
    codes = (mag_idx | sign_bit).reshape(rows, cols)

    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed = (lo | (hi << 4)).astype(np.uint8)
    return packed, scale_u8, np.array([s2], dtype=np.float32)


def dequantize_mxfp8_numpy(
    weight_f8_u8: np.ndarray,
    weight_scale_inv_u8: np.ndarray,
    *,
    group_size: int = 32,
) -> np.ndarray:
    """Reference CPU dequantization of OCP MXFP8 (`F8_E4M3` + `U8` E8M0 block scale per 32).

    Used by the 250 MXFP8 layers inside `Muse-Glimmer-1.5-30B-NVFP4`'s ViT-G/14 vision tower.
    """
    w_u8 = np.asarray(weight_f8_u8, dtype=np.uint8)
    e8m0 = np.asarray(weight_scale_inv_u8, dtype=np.uint8)
    # E8M0 unsigned exponent: value = 2^(e - 127) (0xFF is NaN -> treat as 0.0)
    scales = np.where(e8m0 == 255, 0.0, np.ldexp(1.0, e8m0.astype(np.int32) - 127)).astype(np.float32)
    w_f32 = FP8_E4M3FN_LUT[w_u8]
    return (w_f32 * np.repeat(scales, group_size, axis=-1)).astype(np.float32)


def quantize_mxfp8_numpy(
    weight_f32: np.ndarray,
    *,
    group_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float32 matrix `(rows, K)` (K % 32 == 0) to OCP MXFP8 (`F8_E4M3` + `E8M0`)."""
    w = np.asarray(weight_f32, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % group_size) != 0:
        raise ValueError(f"MXFP8 requires 2D weight with K % {group_size} == 0, got {w.shape}")
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // group_size, group_size)
    blk_amax = np.max(np.abs(blocks), axis=-1)
    # Choose smallest power-of-two scale >= blk_amax / 448.0
    raw_exp = np.where(blk_amax > 0.0, np.ceil(np.log2(np.maximum(blk_amax / 448.0, 2.0 ** -127))), -127.0)
    e8m0 = np.clip(raw_exp + 127.0, 0, 254).astype(np.uint8)
    eff_scale = np.ldexp(1.0, e8m0.astype(np.int32) - 127).astype(np.float32)
    normed = blocks / np.where(eff_scale > 0.0, eff_scale, 1.0)[..., None]

    # Quantize to nearest signed FP8 E4M3FN code
    pos_lut = FP8_E4M3FN_LUT[:127]
    mag_idx = np.abs(np.abs(normed)[..., None] - pos_lut).argmin(axis=-1).astype(np.uint8)
    sign_bit = (normed < 0.0).astype(np.uint8) << 7
    w_u8 = (mag_idx | sign_bit).reshape(rows, cols)
    return w_u8, e8m0


def write_safetensors_file(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    """Write a minimal `.safetensors` file from `{name: (dtype, shape, raw_bytes)}`."""
    header: dict[str, Any] = {}
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)
