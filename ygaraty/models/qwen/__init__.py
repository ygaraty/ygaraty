"""Qwen family declarative ShapeTape inference recipes."""

from .qwen4_tape import build_qwen4_tape
from .qwen3moe_tape import (
    build_qwen3moe_tape,
    compile_qwen3moe_direct_stage,
    inspect_qwen3moe_gguf,
)
from .qwen35_direct import (
    compile_qwen35_direct_stage,
    inspect_qwen35_gguf,
    plan_and_compile_qwen35,
)
from .qwen35_tape import (
    QWEN35_PRESETS,
    build_qwen35_tape,
    compile_qwen35_distribution,
    compile_qwen35_stage,
    preset_manifest,
)
from .qwen_vision_tape import (
    build_qwen_vision_tape,
    compile_qwen_vision_stage,
)

__all__ = [
    "QWEN35_PRESETS",
    "build_qwen4_tape",
    "build_qwen3moe_tape",
    "build_qwen35_tape",
    "build_qwen_vision_tape",
    "compile_qwen3moe_direct_stage",
    "compile_qwen35_direct_stage",
    "compile_qwen35_distribution",
    "compile_qwen35_stage",
    "compile_qwen_vision_stage",
    "inspect_qwen3moe_gguf",
    "inspect_qwen35_gguf",
    "plan_and_compile_qwen35",
    "preset_manifest",
]
