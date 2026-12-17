"""Multimodal preprocessing, mmproj GGUF loading, and Qwen vision encoding."""

from .image import decode_image_source, extract_qwen_patches, smart_resize
from .metal_vision import NativeMetalVisionEncoder
from .mmproj import MmprojConfig, MmprojModel, inspect_mmproj_gguf, load_mmproj
from .qwen_vision import (
    QwenVisionEncoder,
    compute_mrope_positions,
    merge_multimodal_embeddings,
)

__all__ = [
    "MmprojConfig",
    "MmprojModel",
    "NativeMetalVisionEncoder",
    "QwenVisionEncoder",
    "compute_mrope_positions",
    "decode_image_source",
    "extract_qwen_patches",
    "inspect_mmproj_gguf",
    "load_mmproj",
    "merge_multimodal_embeddings",
    "smart_resize",
]
