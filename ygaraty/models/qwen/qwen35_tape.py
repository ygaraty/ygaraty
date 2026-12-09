"""Qwen3.5 & Qwen3-MoE ShapeTape inference distribution entry points."""

from __future__ import annotations

from ygaraty.backends.webgpu.distribution import (
    compile_distribution as compile_qwen35_distribution,
)
from ygaraty.backends.webgpu.distribution import (
    compile_stage as compile_qwen35_stage,
)

__all__ = ["compile_qwen35_distribution", "compile_qwen35_stage"]
