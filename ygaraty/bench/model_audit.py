"""Programmatic single-worker model audit for ShapeTape inference models.

Compares unfused vs fused ShapeTape dispatch counts, buffer arena reuse,
memory residency, and memory-bandwidth decode ceilings across hardware targets
(e.g., Apple M5 24 GB and AMD Radeon 680M 16 GB).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ygaraty.compiler.gguf_planner import (
    GIB,
    WorkerProfile,
    evaluate_stage,
    extract_gguf_profile,
)
from ygaraty.compiler.kernel_registry import link_stage_image
from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir
from ygaraty.models.qwen.qwen35_tape import build_qwen35_tape, preset_manifest

APPLE_M5 = WorkerProfile(
    name="Apple M5 (24 GB)",
    memory_budget_bytes=24 * GIB,
    bandwidth_gb_s=155.0,
    backend="metal",
)
AMD_680M = WorkerProfile(
    name="AMD Radeon 680M (16 GB)",
    memory_budget_bytes=14 * GIB,
    bandwidth_gb_s=85.0,
    backend="vulkan",
)


@dataclass(frozen=True)
class ModelAuditReport:
    name: str
    layers: int
    active_weight_mib: float
    kv_per_slot_mib: float
    unfused_dispatches: int
    fused_dispatches: int
    dispatch_reduction_pct: float
    arena_reuse_ratio: float
    m5_fits_single: bool
    m5_ceiling_tok_s: float
    amd_fits_single: bool
    amd_ceiling_tok_s: float


def audit_qwen35_preset(
    name: str,
    *,
    context: int = 16384,
) -> ModelAuditReport:
    """Audit one Qwen3.5/S5 preset through ShapeTape -> StageImageV2 -> Metal/Vulkan."""
    manifest = preset_manifest(name, context=context)
    layers = manifest["config"]["layers"]
    profile = extract_gguf_profile(manifest, context=context)

    unfused_tape = build_qwen35_tape(
        manifest, 0, layers, context=context, fuse_projections=False
    )
    fused_tape = build_qwen35_tape(
        manifest, 0, layers, context=context, fuse_projections=True
    )

    unfused_ir = lower_tape_to_stage_ir(
        unfused_tape, manifest, first=0, last=layers, context=context
    )
    fused_ir = lower_tape_to_stage_ir(
        fused_tape, manifest, first=0, last=layers, context=context
    )
    # Verify both Metal and Vulkan linking succeed on the fused Stage Image IR v2.
    link_stage_image(fused_ir, target="metal")
    link_stage_image(fused_ir, target="vulkan")

    unfused_cmds = len(unfused_ir["programs"][0][0]["commands"])
    fused_cmds = len(fused_ir["programs"][0][0]["commands"])
    reduction = (
        100.0 * (unfused_cmds - fused_cmds) / unfused_cmds
        if unfused_cmds > 0
        else 0.0
    )

    m5_stage = evaluate_stage(profile, APPLE_M5, 0, 0, layers)
    amd_stage = evaluate_stage(profile, AMD_680M, 0, 0, layers)

    active_bytes = sum(layer.active_weight_bytes for layer in profile.layers) + profile.head_bytes
    kv_bytes = sum(layer.kv_per_slot_bytes for layer in profile.layers)

    return ModelAuditReport(
        name=name,
        layers=layers,
        active_weight_mib=round(active_bytes / (1024**2), 1),
        kv_per_slot_mib=round(kv_bytes / (1024**2), 1),
        unfused_dispatches=unfused_cmds,
        fused_dispatches=fused_cmds,
        dispatch_reduction_pct=round(reduction, 1),
        arena_reuse_ratio=float(fused_ir["arena"]["reuseRatio"]),
        m5_fits_single=m5_stage.fits_memory,
        m5_ceiling_tok_s=round(1000.0 / max(m5_stage.estimated_decode_ms, 1e-3), 1),
        amd_fits_single=amd_stage.fits_memory,
        amd_ceiling_tok_s=round(1000.0 / max(amd_stage.estimated_decode_ms, 1e-3), 1),
    )


def audit_all_small_to_mid(context: int = 16384) -> list[dict[str, Any]]:
    return [
        audit_qwen35_preset(name, context=context).__dict__
        for name in ("qwen3.5-0.8b", "s5-nano", "qwen3.5-9b")
    ]


def audit_all_qwen35_presets(context: int = 16384) -> list[dict[str, Any]]:
    return [
        audit_qwen35_preset(name, context=context).__dict__
        for name in (
            "qwen3.5-0.8b",
            "qwen3.5-2b",
            "qwen3.5-4b",
            "s5-nano",
            "qwen3.5-9b",
            "qwen3.8-27b",
        )
    ]
