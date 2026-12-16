"""Image decoding, Qwen-VL dynamic smart-resize, normalization, and patch extraction."""

from __future__ import annotations

import base64
import io
import math
import struct
import zlib
from pathlib import Path

import numpy as np

from .mmproj import DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_png_pure(data: bytes) -> np.ndarray:
    """Minimal pure-Python PNG decoder fallback (8-bit RGB/RGBA/L) when Pillow is absent."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Unsupported image format (install Pillow for JPEG/WebP support)")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            if bit_depth != 8 or comp != 0 or filt != 0 or interlace != 0:
                raise ValueError("Pure-Python PNG fallback only supports non-interlaced 8-bit PNGs")
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    channels = {0: 1, 2: 3, 6: 4}.get(color_type)
    if channels is None or width <= 0 or height <= 0:
        raise ValueError(f"Unsupported PNG color_type={color_type} or dimensions")
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = np.zeros((height, stride), dtype=np.uint8)
    idx = 0
    for y in range(height):
        ftype = raw[idx]
        idx += 1
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=idx).copy()
        idx += stride
        prev = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
        if ftype == 1:
            for x in range(channels, stride):
                row[x] = (int(row[x]) + int(row[x - channels])) & 0xFF
        elif ftype == 2:
            row = ((row.astype(np.int32) + prev.astype(np.int32)) & 0xFF).astype(np.uint8)
        elif ftype == 3:
            for x in range(stride):
                left = int(row[x - channels]) if x >= channels else 0
                up = int(prev[x])
                row[x] = (int(row[x]) + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            for x in range(stride):
                a = int(row[x - channels]) if x >= channels else 0
                b = int(prev[x])
                c = int(prev[x - channels]) if x >= channels else 0
                row[x] = (int(row[x]) + _paeth(a, b, c)) & 0xFF
        elif ftype != 0:
            raise ValueError(f"Unsupported PNG filter type {ftype}")
        out[y] = row
    img = out.reshape(height, width, channels)
    if channels == 1:
        img = np.repeat(img, 3, axis=2)
    elif channels == 4:
        img = img[:, :, :3]
    return img


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode encoded image bytes into an (H, W, 3) uint8 RGB NumPy array."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImportError:
        return _decode_png_pure(data)


def decode_image_source(url_or_path: str) -> np.ndarray:
    """Decode an OpenAI `image_url` (data: URI) or local file path to (H, W, 3) uint8 RGB."""
    if url_or_path.startswith("data:"):
        header, _, payload = url_or_path.partition(",")
        if ";base64" not in header.lower() or not payload:
            raise ValueError("data: image URL must be base64-encoded")
        return decode_image_bytes(base64.b64decode(payload))
    if url_or_path.startswith(("http://", "https://")):
        raise ValueError("Remote HTTP image URLs are disabled; pass a base64 data: URI or local path")
    p = Path(url_or_path).expanduser()
    if not p.is_file():
        raise ValueError(f"Image file not found: {url_or_path}")
    return decode_image_bytes(p.read_bytes())


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 28,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
) -> tuple[int, int]:
    """Qwen-VL dynamic resolution resize preserving aspect ratio on a `factor` grid."""
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be positive")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Image aspect ratio must be <= 200")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def _resize_rgb(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize (H, W, 3) uint8 RGB image using Pillow bicubic or NumPy bilinear fallback."""
    if img.shape[0] == target_h and img.shape[1] == target_w:
        return img.astype(np.float32)
    try:
        from PIL import Image  # type: ignore

        resized = Image.fromarray(img).resize((target_w, target_h), Image.Resampling.BICUBIC)
        return np.asarray(resized, dtype=np.float32)
    except ImportError:
        src_h, src_w = img.shape[:2]
        y = np.linspace(0.0, src_h - 1.0, target_h, dtype=np.float32)
        x = np.linspace(0.0, src_w - 1.0, target_w, dtype=np.float32)
        y0 = np.floor(y).astype(np.int32)
        x0 = np.floor(x).astype(np.int32)
        y1 = np.minimum(y0 + 1, src_h - 1)
        x1 = np.minimum(x0 + 1, src_w - 1)
        wy = (y - y0)[:, None, None]
        wx = (x - x0)[None, :, None]
        f = img.astype(np.float32)
        top = f[y0][:, x0] * (1.0 - wx) + f[y0][:, x1] * wx
        bot = f[y1][:, x0] * (1.0 - wx) + f[y1][:, x1] * wx
        return top * (1.0 - wy) + bot * wy


def extract_qwen_patches(
    rgb: np.ndarray,
    *,
    patch_size: int = 14,
    spatial_merge_size: int = 2,
    temporal_patch_size: int = 2,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
    image_mean: tuple[float, float, float] = DEFAULT_IMAGE_MEAN,
    image_std: tuple[float, float, float] = DEFAULT_IMAGE_STD,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Preprocess an RGB image into Qwen-VL merged-order patches and `(grid_t, grid_h, grid_w)`.

    Returns:
      - patches: float32 array of shape `[num_patches, C * temporal_patch_size * patch_size * patch_size]`
        ordered in `(grid_t, grid_h // merge, grid_w // merge, merge, merge)` spatial-merge blocks.
      - grid_thw: `(1, grid_h, grid_w)` where post-merger vision token count is
        `(grid_h // spatial_merge_size) * (grid_w // spatial_merge_size)`.
    """
    factor = patch_size * spatial_merge_size
    new_h, new_w = smart_resize(
        rgb.shape[0],
        rgb.shape[1],
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    resized = _resize_rgb(rgb, new_h, new_w) / 255.0
    mean = np.asarray(image_mean, dtype=np.float32)[None, None, :]
    std = np.asarray(image_std, dtype=np.float32)[None, None, :]
    norm = (resized - mean) / std  # (H, W, 3)

    # Repeat single image frame across temporal_patch_size (Qwen-VL treats images as T=temporal_patch_size).
    chw = np.transpose(norm, (2, 0, 1))  # (3, H, W)
    frames = np.repeat(chw[None, :, :, :], temporal_patch_size, axis=0)  # (T, 3, H, W)

    grid_t = 1
    grid_h = new_h // patch_size
    grid_w = new_w // patch_size
    m = spatial_merge_size

    # Reshape into spatial-merge block order:
    # (grid_t, T, 3, grid_h // m, m, P, grid_w // m, m, P)
    # -> (grid_t, grid_h // m, grid_w // m, m, m, 3, T, P, P)
    patches = frames.reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // m,
        m,
        patch_size,
        grid_w // m,
        m,
        patch_size,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = patches.reshape(
        grid_t * grid_h * grid_w,
        3 * temporal_patch_size * patch_size * patch_size,
    ).astype(np.float32, copy=False)
    return patches, (grid_t, grid_h, grid_w)
