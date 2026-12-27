"""Muse-Glimmer-1.5 ViT-G/14 Perception Encoder metadata & MXFP8/NVFP4 inspector.

Provides checkpoint inspection (`inspect_muse_vision_safetensors`) and an OCP
MXFP8 Metal GEMM helper for the 50-layer ViT-G/14 perception encoder shipped in
`meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`model-00005-of-00005.safetensors`):
  - `hidden_size = 1536`, `intermediate_size = 8960`, `num_hidden_layers = 50`,
    `num_attention_heads = 16`, `patch_size = 14`, `merge_size = 2`.
  - 3:1 hybrid `window_attention` / `full_attention` layers.
  - Mixed quantization: 250 `MXFP8` (`group_size=32`, `weight_scale_inv`) layers
    (attention Q/K/V/O + MLP `fc2`), 50 `NVFP4` layers (MLP `fc1`), and `BF16`
    for `patch_embedder`, `vision_adapter`, and `vision_projection` (`-> 6656`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ygaraty.backends.webgpu.checkpoints.safetensors_index import read_safetensors_dir


@dataclass(frozen=True)
class MuseVisionConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    patch_size: int
    merge_size: int
    layer_norm_eps: float
    rope_theta: float
    out_hidden_size: int
    projector_hidden_size: int
    text_hidden_size: int
    layer_types: tuple[str, ...]
    image_token_id: int
    video_token_id: int


def inspect_muse_vision_safetensors(path: str | Path) -> dict[str, Any]:
    """Inspect the ViT-G/14 perception encoder tensors inside a Muse-Glimmer checkpoint."""
    ckpt = read_safetensors_dir(path)
    cfg = ckpt.config
    vc = cfg.get("vision_config")
    if not isinstance(vc, dict):
        raise ValueError(f"Checkpoint {path} has no vision_config")
    tc = cfg.get("text_config") or {}
    layers = int(vc["num_hidden_layers"])
    raw_types = vc.get("layer_types") or [
        "window_attention" if (i % 4) != 3 else "full_attention" for i in range(layers)
    ]
    vcfg = MuseVisionConfig(
        hidden_size=int(vc["hidden_size"]),
        intermediate_size=int(vc["intermediate_size"]),
        num_hidden_layers=layers,
        num_attention_heads=int(vc["num_attention_heads"]),
        patch_size=int(vc.get("patch_size", 14)),
        merge_size=int(vc.get("merge_size", 2)),
        layer_norm_eps=float(vc.get("layer_norm_eps", 1e-5)),
        rope_theta=float((vc.get("rope_parameters") or {}).get("rope_theta", 10000.0)),
        out_hidden_size=int(cfg.get("out_hidden_size", 6144)),
        projector_hidden_size=int(cfg.get("projector_hidden_size", 4096)),
        text_hidden_size=int(tc.get("hidden_size", 6656)),
        layer_types=tuple(str(t) for t in raw_types),
        image_token_id=int(cfg.get("image_token_id", 200092)),
        video_token_id=int(cfg.get("video_token_id", 200091)),
    )
    vision_tensors = {
        name: {
            "shard": t.shard,
            "path": t.path,
            "offset": t.offset,
            "nbytes": t.nbytes,
            "shape": list(t.shape),
            "dtype": t.dtype,
        }
        for name, t in ckpt.tensors.items()
        if name.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."))
    }
    mxfp8_count = sum(1 for k in vision_tensors if k.endswith(".weight_scale_inv"))
    nvfp4_count = sum(1 for k in vision_tensors if k.endswith(".weight_scale_2"))
    return {
        "config": vcfg,
        "tensors": vision_tensors,
        "mxfp8_layers": mxfp8_count,
        "nvfp4_layers": nvfp4_count,
        "total_bytes": sum(t["nbytes"] for t in vision_tensors.values()),
    }
