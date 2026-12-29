"""Unified native Metal, Vulkan, and ROCm/HIP GPU training backend."""

from .executor import (
    MetalTrainingExecutor,
    NativeTrainingExecutor,
    is_hip_available,
    is_metal_available,
    is_vulkan_available,
)

__all__ = [
    "MetalTrainingExecutor",
    "NativeTrainingExecutor",
    "is_hip_available",
    "is_metal_available",
    "is_vulkan_available",
]
