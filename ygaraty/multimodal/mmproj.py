"""Direct GGUF loader for multimodal projector (`mmproj-*.gguf`) sidecars.

Supports Qwen2.5-VL / Qwen3.5 / Qwen4 vision projectors (`clip.projector_type` in
`qwen2vl_merger`, `qwen2.5vl_merger`, `qwen3vl_merger`, `qwen35_merger`, `qwen4_merger`)
stored as F32, F16, BF16, or Q8_0 tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ygaraty.backends.webgpu.checkpoints import gguf_remote


DEFAULT_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
DEFAULT_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True, slots=True)
class MmprojConfig:
    projector_type: str
    has_vision: bool
    has_audio: bool
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    projection_dim: int
    eps: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    min_pixels: int
    max_pixels: int
    use_gelu: bool = False
    use_rms_norm: bool = True


def _dequantize_q8_0(raw: bytes, nelems: int) -> np.ndarray:
    """Decode GGML Q8_0 (32 values + fp16 scale per 34-byte block) to float32."""
    n_blocks = nelems // 32
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    scales = arr[:, :2].view(np.float16).astype(np.float32)  # (n_blocks, 1)
    quants = arr[:, 2:].view(np.int8).astype(np.float32)  # (n_blocks, 32)
    return (scales * quants).reshape(-1)


def _decode_tensor(raw: bytes, kind: str, shape: tuple[int, ...]) -> np.ndarray:
    nelems = int(np.prod(shape))
    if kind == "F32":
        arr = np.frombuffer(raw, dtype="<f4", count=nelems).copy()
    elif kind == "F16":
        arr = np.frombuffer(raw, dtype="<f2", count=nelems).astype(np.float32)
    elif kind == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2", count=nelems)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).copy()
    elif kind == "Q8_0":
        arr = _dequantize_q8_0(raw, nelems)
    else:
        raise ValueError(f"Unsupported mmproj tensor format: {kind!r}")
    return arr.reshape(shape)


def dequantize_rows(
    raw_rows: bytes, kind: str, n_rows: int, hidden: int
) -> np.ndarray:
    """Decode `n_rows` packed rows of `kind` into float32 shape `(n_rows, hidden)`."""
    if kind in ("F32", "F16", "BF16", "Q8_0"):
        return _decode_tensor(raw_rows, kind, (n_rows, hidden))
    import gguf
    from gguf.constants import GGMLQuantizationType

    qtype = GGMLQuantizationType[kind]
    arr = np.frombuffer(raw_rows, dtype=np.uint8)
    out = gguf.quants.dequantize(np.ascontiguousarray(arr), qtype)
    return out.astype(np.float32, copy=False).reshape(n_rows, hidden)


def _meta(header: Any, *keys: str, default: Any = None) -> Any:
    meta = getattr(header, "metadata", None) or getattr(header, "meta", {})
    for key in keys:
        if key in meta:
            return meta[key]
    return default


def inspect_mmproj_gguf(path: str | Path) -> dict[str, Any]:
    """Read metadata and tensor directory from an mmproj GGUF file without loading weights."""
    p = Path(path).expanduser().resolve()
    header = gguf_remote.read_split_headers([p])

    projector_type = str(_meta(header, "clip.projector_type", default="qwen2.5vl_merger"))
    has_vision = bool(_meta(header, "clip.has_vision_encoder", default=True))
    has_audio = bool(_meta(header, "clip.has_audio_encoder", default=False))

    patch_size = int(_meta(header, "clip.vision.patch_size", default=14))
    spatial_merge = int(_meta(header, "clip.vision.spatial_merge_size", default=2))
    temporal_patch = int(_meta(header, "clip.vision.temporal_patch_size", default=2))
    hidden = int(_meta(header, "clip.vision.embedding_length", default=1280))
    ffn = int(_meta(header, "clip.vision.feed_forward_length", default=3420))
    layers = int(_meta(header, "clip.vision.block_count", default=32))
    heads = int(_meta(header, "clip.vision.attention.head_count", default=16))
    proj_dim = int(_meta(header, "clip.vision.projection_dim", default=hidden))
    eps = float(_meta(header, "clip.vision.attention.layer_norm_epsilon", default=1e-6))

    mean_raw = _meta(header, "clip.vision.image_mean", default=DEFAULT_IMAGE_MEAN)
    std_raw = _meta(header, "clip.vision.image_std", default=DEFAULT_IMAGE_STD)
    image_mean = tuple(float(x) for x in mean_raw[:3])
    image_std = tuple(float(x) for x in std_raw[:3])

    min_pixels = int(_meta(header, "clip.vision.min_pixels", default=56 * 56))
    max_pixels = int(_meta(header, "clip.vision.max_pixels", default=14 * 14 * 4 * 1280))
    use_gelu = bool(_meta(header, "clip.use_gelu", default=False))
    use_rms_norm = "v.blk.0.ln1.bias" not in header.tensors

    config = MmprojConfig(
        projector_type=projector_type,
        has_vision=has_vision,
        has_audio=has_audio,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge,
        temporal_patch_size=temporal_patch,
        hidden_size=hidden,
        intermediate_size=ffn,
        num_layers=layers,
        num_heads=heads,
        projection_dim=proj_dim,
        eps=eps,
        image_mean=image_mean,
        image_std=image_std,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_gelu=use_gelu,
        use_rms_norm=use_rms_norm,
    )
    tensors = {
        name: {
            "offset": int(t.offset),
            "nbytes": int(t.nbytes),
            "shape": tuple(int(d) for d in t.shape),
            "kind": str(t.kind),
        }
        for name, t in header.tensors.items()
    }
    return {
        "path": str(p),
        "config": config,
        "tensors": tensors,
    }


class MmprojModel:
    """Loaded mmproj GGUF weights backed by float32 NumPy arrays."""

    def __init__(self, path: str | Path, config: MmprojConfig, tensors: dict[str, np.ndarray]):
        self.path = Path(path)
        self.config = config
        self.tensors = tensors

    def get(self, *names: str, required: bool = True) -> np.ndarray | None:
        for name in names:
            if name in self.tensors:
                return self.tensors[name]
        if required:
            raise KeyError(f"Missing required mmproj tensor (tried {names!r})")
        return None


def load_mmproj(path: str | Path) -> MmprojModel:
    """Load an mmproj GGUF file into memory as float32 NumPy tensors."""
    info = inspect_mmproj_gguf(path)
    p = Path(info["path"])
    arrays: dict[str, np.ndarray] = {}
    with p.open("rb") as fh:
        for name, meta in info["tensors"].items():
            fh.seek(meta["offset"])
            raw = fh.read(meta["nbytes"])
            if len(raw) != meta["nbytes"]:
                raise ValueError(f"Truncated mmproj tensor {name!r} in {p}")
            arrays[name] = _decode_tensor(raw, meta["kind"], meta["shape"])
    return MmprojModel(p, info["config"], arrays)
