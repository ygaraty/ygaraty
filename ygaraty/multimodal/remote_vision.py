"""Coordinator-side client for dispatching vision encoding to a remote `stageRole="vision"` worker.

Packs Qwen-VL image patches into the binary ``vision_patches`` wire format consumed by
``agent.c`` / ``packed_stage.inc`` (``run_vision_step``) and unpacks the resulting
``[n_merged, projection_dim]`` float32 embeddings ready for Stage 0 ``prompt_hidden``.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .image import decode_image_source, extract_qwen_patches
from .mmproj import MmprojConfig, MmprojModel


def pack_vision_patches_packet(
    patches: np.ndarray,
    grid_thw: tuple[int, int, int],
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
) -> bytes:
    """Serialize patches + grid geometry into the ``vision_patches`` wire packet.

    Header: ``<4I`` = ``(n_patches, grid_h, grid_w, patch_dim)`` followed by
    contiguous little-endian float32 frame-0 patch features ``[n_patches, 3 * P * P]``.
    """
    grid_t, grid_h, grid_w = grid_thw
    n_patches = int(patches.shape[0])
    if n_patches != grid_t * grid_h * grid_w:
        raise ValueError(f"Patch count {n_patches} does not match grid {grid_thw}")
    patch_dim = 3 * patch_size * patch_size
    f0 = np.ascontiguousarray(
        patches.reshape(n_patches, 3, temporal_patch_size, patch_size, patch_size)[:, :, 0, :, :].reshape(
            n_patches, patch_dim
        ),
        dtype="<f4",
    )
    header = struct.pack("<4I", n_patches, int(grid_h), int(grid_w), int(patch_dim))
    return header + f0.tobytes()


def unpack_vision_embeddings_reply(
    raw: bytes,
    *,
    n_patches: int,
    spatial_merge_size: int,
    projection_dim: int,
) -> np.ndarray:
    """Decode raw float32 embeddings returned by a remote ``stageRole="vision"`` worker."""
    merge_area = spatial_merge_size * spatial_merge_size
    n_merged = n_patches // merge_area
    expected_bytes = n_merged * projection_dim * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Remote vision worker returned {len(raw)} bytes, expected {expected_bytes} "
            f"({n_merged} tokens x {projection_dim} floats)"
        )
    return np.frombuffer(raw, dtype="<f4").reshape(n_merged, projection_dim).copy()


class RemoteVisionClient:
    """Drop-in vision encoder proxy that executes on a dedicated remote GPU contributor."""

    def __init__(
        self,
        cfg: MmprojConfig,
        dispatch_fn: Callable[[bytes], bytes],
        *,
        max_patches: int = 2304,
    ):
        self.cfg = cfg
        self._dispatch_fn = dispatch_fn
        self.max_patches = int(max_patches)

    @classmethod
    def from_mmproj(
        cls,
        mmproj_path: str | Path,
        dispatch_fn: Callable[[bytes], bytes],
        *,
        max_patches: int = 2304,
    ) -> RemoteVisionClient:
        info = MmprojModel.inspect(mmproj_path)
        return cls(info["config"], dispatch_fn, max_patches=max_patches)

    def encode_patches(
        self, patches: np.ndarray, grid_thw: tuple[int, int, int]
    ) -> np.ndarray:
        cfg = self.cfg
        n_patches = int(patches.shape[0])
        if n_patches > self.max_patches:
            raise ValueError(f"Image has {n_patches} patches, exceeding max_patches={self.max_patches}")
        packet = pack_vision_patches_packet(
            patches,
            grid_thw,
            patch_size=cfg.patch_size,
            temporal_patch_size=cfg.temporal_patch_size,
        )
        raw = self._dispatch_fn(packet)
        return unpack_vision_embeddings_reply(
            raw,
            n_patches=n_patches,
            spatial_merge_size=cfg.spatial_merge_size,
            projection_dim=cfg.projection_dim,
        )

    def encode_image(self, url_or_path: str) -> tuple[np.ndarray, tuple[int, int, int]]:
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
