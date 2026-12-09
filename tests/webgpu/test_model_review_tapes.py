"""Tests for Qwen3.5/S5 ShapeTape inference recipes and single-worker model audit."""

from __future__ import annotations

import pytest

from ygaraty.compiler.kernel_registry import link_stage_image
from ygaraty.compiler.model_audit import audit_qwen35_preset
from ygaraty.compiler.stage_ir import FORMAT_V2, validate_stage_image
from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir
from ygaraty.models.qwen import build_qwen35_tape, preset_manifest


@pytest.mark.parametrize("model_name", ["qwen3.5-0.8b", "s5-nano", "qwen3.5-9b"])
def test_qwen35_presets_lower_from_shapetape_and_link_metal_vulkan(model_name):
    manifest = preset_manifest(model_name, context=16384)
    layers = manifest["config"]["layers"]

    fused_tape = build_qwen35_tape(
        manifest, 0, layers, context=16384, fuse_projections=True
    )
    unfused_tape = build_qwen35_tape(
        manifest, 0, layers, context=16384, fuse_projections=False
    )

    # Persistent states declared for every layer (conv + delta on linear, kv on full)
    assert len(fused_tape.states) >= layers

    fused_ir = lower_tape_to_stage_ir(
        fused_tape, manifest, first=0, last=layers, context=16384
    )
    unfused_ir = lower_tape_to_stage_ir(
        unfused_tape, manifest, first=0, last=layers, context=16384
    )
    assert fused_ir["format"] == FORMAT_V2
    validate_stage_image(fused_ir)

    # Fused projections strictly reduce per-token GPU dispatch count
    assert len(fused_ir["programs"][0][0]["commands"]) < len(
        unfused_ir["programs"][0][0]["commands"]
    )
    # Buffer arena aliases non-overlapping intermediates across all layers
    assert fused_ir["arena"]["reuseRatio"] > 4.0

    metal = link_stage_image(fused_ir, target="metal")
    vulkan = link_stage_image(fused_ir, target="vulkan")
    assert metal["target"] == "metal-ir-v2"
    assert vulkan["target"] == "vulkan-ir-v2"
    validate_stage_image(metal)
    validate_stage_image(vulkan)


def test_model_audit_single_worker_speed_ordering():
    r_08 = audit_qwen35_preset("qwen3.5-0.8b")
    r_s5 = audit_qwen35_preset("s5-nano")
    r_9b = audit_qwen35_preset("qwen3.5-9b")

    assert r_08.m5_fits_single and r_s5.m5_fits_single and r_9b.m5_fits_single
    assert r_08.amd_fits_single and r_s5.amd_fits_single and r_9b.amd_fits_single
    # Smaller models must have strictly higher single-worker tok/s ceilings
    assert r_08.m5_ceiling_tok_s > r_s5.m5_ceiling_tok_s > r_9b.m5_ceiling_tok_s
    # Projection fusion cuts ~35-45% of per-token GPU dispatches
    assert r_08.dispatch_reduction_pct > 30.0
    assert r_s5.dispatch_reduction_pct > 30.0
    assert r_9b.dispatch_reduction_pct > 30.0


def test_direct_qwen35_stage_and_heterogeneous_27b_plan_compile():
    from ygaraty.compiler.model_audit import AMD_680M, APPLE_M5
    from ygaraty.models.qwen import (
        compile_qwen35_direct_stage,
        plan_and_compile_qwen35,
    )

    # Single-worker direct Metal compile for 0.8B, s5-nano, 9B with new fused kernels
    for name in ("qwen3.5-0.8b", "s5-nano", "qwen3.5-9b"):
        manifest = preset_manifest(name, context=16384)
        layers = manifest["config"]["layers"]
        img = compile_qwen35_direct_stage(
            manifest, 0, layers, target="metal", context=16384
        )
        assert img["target"] == "metal-ir-v2"
        entries = {s["entry"] for s in img["shaders"]}
        assert {"q4k_delta_fused", "q4k_gate_up_swiglu", "q6k_down_res"} <= entries
        validate_stage_image(img)

    # 2-worker heterogeneous AMD 680M (Vulkan) + Apple M5 (Metal) on Qwen3.8-27B
    m27 = preset_manifest("qwen3.8-27b", context=16384)
    plan, images = plan_and_compile_qwen35(m27, [AMD_680M, APPLE_M5], context=16384)
    assert plan.fits_all is True
    assert len(images) == 2
    assert images[0]["target"] == "vulkan-ir-v2"
    assert images[1]["target"] == "metal-ir-v2"
    # M5 gets strictly more layers than AMD 680M
    assert (plan.stages[1].last - plan.stages[1].first) > (
        plan.stages[0].last - plan.stages[0].first
    )
    for img in images:
        validate_stage_image(img)
