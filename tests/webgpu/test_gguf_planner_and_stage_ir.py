"""Tests for direct-GGUF distributed planner (Part 1) and Stage Image IR v2 (Part 2)."""

from __future__ import annotations

import pytest

from ygaraty.backends.native.qwen4_session import Session
from ygaraty.compiler.cost import task_work
from ygaraty.compiler.gguf_planner import (
    GIB,
    MIB,
    WorkerProfile,
    extract_gguf_profile,
    plan_distributed_stages,
)
from ygaraty.compiler.stage_ir import (
    FORMAT_V1,
    FORMAT_V2,
    StageImageV2Builder,
    validate_stage_image,
)


def _mock_qwen4_manifest(layers: int = 40, context: int = 32768) -> dict:
    """Realistic Qwen4-35B-A3B IQ2_S-like manifest for planner & IR tests."""
    recurrent = [(i % 4) != 3 for i in range(layers)]
    tensors: dict[str, dict] = {
        "token_embd.weight": {
            "shard": 0,
            "offset": 4096,
            "nbytes": 200 * MIB,
            "shape": [151936, 2048],
            "kind": "Q4_K",
        },
        "output_norm.weight": {
            "shard": 0,
            "offset": 4096 + 200 * MIB,
            "nbytes": 8192,
            "shape": [2048],
            "kind": "F32",
        },
        "output.weight": {
            "shard": 0,
            "offset": 4096 + 201 * MIB,
            "nbytes": 220 * MIB,
            "shape": [151936, 2048],
            "kind": "Q6_K",
        },
        "per_layer_token_embd.weight": {
            "shard": 1,
            "offset": 4096,
            "nbytes": 1900 * MIB,
            "shape": [1048576, 1024],
            "kind": "IQ4_NL",
        },
    }
    off = 4096 + 430 * MIB
    for i in range(layers):
        p = f"blk.{i}."
        if recurrent[i]:
            tensors[p + "attn_qkv.weight"] = {
                "shard": 0,
                "offset": off,
                "nbytes": 12 * MIB,
                "shape": [6144, 2048],
                "kind": "Q4_K",
            }
            off += 12 * MIB
        else:
            tensors[p + "attn_q.weight"] = {
                "shard": 0,
                "offset": off,
                "nbytes": 14 * MIB,
                "shape": [4096, 2048],
                "kind": "Q4_K",
            }
            off += 14 * MIB
        tensors[p + "ffn_gate_inp.weight"] = {
            "shard": 0,
            "offset": off,
            "nbytes": 2 * MIB,
            "shape": [256, 2048],
            "kind": "F32",
        }
        off += 2 * MIB
        for suffix, nb in (
            ("ffn_gate_exps.weight", 95 * MIB),
            ("ffn_up_exps.weight", 95 * MIB),
            ("ffn_down_exps.weight", 95 * MIB),
        ):
            tensors[p + suffix] = {
                "shard": 0,
                "offset": off,
                "nbytes": nb,
                "shape": [256, 512, 2048],
                "kind": "IQ2_S",
            }
            off += nb
    return {
        "paths": ["Qwen4-35B-A3B-IQ2_S.gguf", "Qwen4-35B-A3B-ngram-Q8_0.gguf"],
        "config": {
            "family": "qwen4",
            "layers": layers,
            "hidden": 2048,
            "hc": 4,
            "heads": 16,
            "kv_heads": 2,
            "head_dim": 256,
            "kh": 16,
            "vh": 32,
            "dh": 128,
            "kernel": 4,
            "top_k": 8,
            "experts": 256,
            "context": context,
            "recurrent": recurrent,
        },
        "tensors": tensors,
    }


def test_extract_gguf_profile_and_heterogeneous_split():
    manifest = _mock_qwen4_manifest(layers=40, context=32768)
    profile = extract_gguf_profile(manifest)
    assert profile.num_layers == 40
    assert profile.ple_bytes == 1900 * MIB
    assert profile.embed_bytes == 200 * MIB
    assert profile.head_bytes == 220 * MIB + 8192

    # Heterogeneous pair: AMD 680M (smaller budget & bandwidth) + Apple M5 (larger & faster).
    amd = WorkerProfile(
        name="amd-680m",
        memory_budget_bytes=12 * GIB,
        bandwidth_gb_s=75.0,
        backend="vulkan",
    )
    m5 = WorkerProfile(
        name="apple-m5",
        memory_budget_bytes=24 * GIB,
        bandwidth_gb_s=155.0,
        backend="metal",
    )
    plan = plan_distributed_stages(profile, [amd, m5], requested_slots=2)
    assert plan.fits_all is True
    assert len(plan.bounds) == 3
    assert plan.bounds[0] == 0 and plan.bounds[-1] == 40
    # Faster/larger M5 must receive strictly more layers than AMD 680M.
    amd_layers = plan.stages[0].last - plan.stages[0].first
    m5_layers = plan.stages[1].last - plan.stages[1].first
    assert m5_layers > amd_layers
    assert plan.stages[0].ple_resident is True
    assert plan.estimated_tok_s > 0


def test_worker_profile_from_capabilities_and_session_plan_splits():
    manifest = _mock_qwen4_manifest(layers=40, context=8192)
    session = Session(
        manifest,
        "deadbeef" * 8,
        None,
        workers=2,
        split=20,
        key="a" * 32,
        api_key="b" * 32,
        max_chats=1,
    )
    caps_a = {
        "memory_budget_bytes": 10 * GIB,
        "bandwidth_gb_s": 80.0,
        "backend": "vulkan",
        "device_name": "Radeon 680M",
    }
    caps_b = {
        "memory_budget_bytes": 24 * GIB,
        "bandwidth_gb_s": 160.0,
        "backend": "metal",
        "device_name": "Apple M5",
    }
    plan = session.plan_splits([caps_a, caps_b])
    session.apply_plan(plan)
    st = session.status()
    assert st["workers"][0]["layers"] == [plan.bounds[0], plan.bounds[1]]
    assert st["workers"][1]["layers"] == [plan.bounds[1], plan.bounds[2]]
    assert "plan" in st
    assert st["plan"]["fits_all"] is True


def test_cost_model_moe_deltanet_qsa():
    assert task_work("moe_matmul", {"top_k": 8, "inner": 512}, (1, 2048), [(1, 2048)]) == 1 * 512 * 2048 * 8
    assert task_work("moe_route", {"experts": 256}, (1, 2048), [(1, 2048)]) == 2048 * 256
    assert task_work("gated_delta", {"v_heads": 32, "head_dim": 128}, (1, 2048), [(1, 2048)]) == 32 * 128 * 128 * 2
    assert task_work("qsa_attention", {"top_k_pools": 512}, (1, 2048), [(1, 2048)]) == 2048 * 512 * 2


def test_stage_ir_v2_compile_qwen4_slice_and_validation():
    from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
    from ygaraty.models.qwen import build_qwen4_tape

    manifest = _mock_qwen4_manifest(layers=8, context=4096)
    tape = build_qwen4_tape(manifest, first=0, last=8, context=4096, mtp_drafts=2)
    img = lower_tape_to_stage_ir(
        tape,
        manifest,
        first=0,
        last=8,
        context=4096,
    )
    assert img["format"] == FORMAT_V2
    validate_stage_image(img)

    # Direct GGUF slices present on weight buffers
    gguf_bufs = [b for b in img["buffers"] if "gguf" in b]
    assert len(gguf_bufs) > 0
    assert any(b["gguf"]["tensor"] == "blk.0.ffn_gate_exps.weight" for b in gguf_bufs)

    # Extended ops present in decode program
    cmds = img["programs"][0][0]["commands"]
    ops = {c["op"] for c in cmds if isinstance(c, dict)}
    assert {"dispatch", "dispatch_indirect", "indexed_dispatch", "sample"} <= ops

    # Speculative MTP block validated
    assert img["speculative"]["mode"] == "mtp"
    assert img["speculative"]["draftCount"] == 2
    assert "draftProgram" in img["speculative"]


def test_stage_ir_rejects_v2_features_in_v1_image():
    bad_v1 = {
        "format": FORMAT_V1,
        "buffers": [
            {
                "id": 0,
                "size": 64,
                "usage": 140,
                "gguf": {
                    "shard": 0,
                    "path": "a.gguf",
                    "tensor": "x",
                    "offset": 0,
                    "length": 64,
                },
            }
        ],
        "shaders": [],
        "bindings": [],
        "programs": [],
    }
    with pytest.raises(ValueError, match="format >= 2"):
        validate_stage_image(bad_v1)

    builder = StageImageV2Builder({"config": {}}, capacity=128, vocab=32)
    builder.buffer("a", 64)
    prog = []
    builder.begin_batch(prog)
    with pytest.raises(ValueError, match="Unknown push patch variable"):
        builder.emit_dispatch("k", ["a"], (1, 1, 1), push=[0], push_patches=[(0, "bogus")])


def test_kernel_registry_links_metal_and_vulkan_stage_images():
    from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image
    from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
    from ygaraty.models.qwen import build_qwen4_tape

    manifest = _mock_qwen4_manifest(layers=4, context=4096)
    tape = build_qwen4_tape(manifest, first=0, last=4, context=4096, mtp_drafts=1)
    portable = lower_tape_to_stage_ir(tape, manifest, first=0, last=4, context=4096)

    metal = link_stage_image(portable, target="metal")
    assert metal["target"] == "metal-ir-v2"
    assert metal["kernelLibrary"]["backend"] == "metal"
    assert all("entry" in s and "cacheKey" in s and "threads" in s for s in metal["shaders"])
    validate_stage_image(metal)

    vulkan = link_stage_image(portable, target="vulkan", spec_constants={"SUBGROUP_SIZE": 64})
    assert vulkan["target"] == "vulkan-ir-v2"
    assert vulkan["kernelLibrary"]["specConstants"]["SUBGROUP_SIZE"] == 64
    assert all(
        s["entry"] == "main" and "define" in s and "cacheKey" in s and "bindings" in s
        for s in vulkan["shaders"]
    )
    validate_stage_image(vulkan)


def test_two_phase_auto_split_barrier_and_stage_image_endpoint():
    from concurrent.futures import ThreadPoolExecutor

    from ygaraty.backends.native.qwen4_contributor import detect_worker_capabilities

    manifest = _mock_qwen4_manifest(layers=40, context=8192)
    session = Session(
        manifest,
        "cafebabe" * 8,
        None,
        workers=2,
        split=20,
        key="a" * 32,
        api_key="b" * 32,
        max_chats=1,
        auto_plan=True,
        plan_timeout=5.0,
    )

    def join_worker(slot: int, budget_gib: int, bw: float, backend: str):
        return session.join(
            {
                "identity": "cafebabe" * 8,
                "executor": "c-wgpu",
                "slot": slot,
                "capabilities": {
                    "memory_budget_bytes": budget_gib * GIB,
                    "bandwidth_gb_s": bw,
                    "backend": backend,
                },
            }
        )

    with ThreadPoolExecutor(2) as pool:
        f0 = pool.submit(join_worker, 0, 12, 75.0, "vulkan")
        f1 = pool.submit(join_worker, 1, 24, 155.0, "metal")
        r0, r1 = f0.result(timeout=5), f1.result(timeout=5)

    assert r0["first"] == 0 and r0["last"] == r1["first"] and r1["last"] == 40
    # M5 (slot 1) must get more layers than AMD 680M (slot 0)
    assert (r1["last"] - r1["first"]) > (r0["last"] - r0["first"])
    assert "planStage" in r0 and r0["planStage"]["pleResident"] is True
    assert "planStage" in r1

    # Unified stage-image generation from the session for both backends
    vk_img = session.stage_image(0, target="vulkan")
    mt_img = session.stage_image(1, target="metal")
    assert vk_img["target"] == "vulkan-ir-v2"
    assert vk_img["layers"] == [r0["first"], r0["last"]]
    assert mt_img["target"] == "metal-ir-v2"
    assert mt_img["layers"] == [r1["first"], r1["last"]]

    caps = detect_worker_capabilities("auto")
    assert caps["memory_budget_bytes"] > 0 and caps["bandwidth_gb_s"] > 0


def test_qwen4_shapetape_lowers_and_links_to_metal_and_vulkan():
    from ygaraty.compiler.kernel_registry import link_stage_image
    from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir
    from ygaraty.models.qwen import build_qwen4_tape

    manifest = _mock_qwen4_manifest(layers=8, context=4096)
    manifest["config"]["ple_layers"] = [0]

    # 1. Build pure ShapeTape graph (zero backend code)
    tape = build_qwen4_tape(manifest, first=0, last=8, context=4096, dflash_drafts=3)
    tape_ops = {n.op for n in tape.nodes}
    assert {
        "embedding",
        "ple_inject",
        "hc_mix",
        "gated_delta",
        "qsa_select_pools",
        "qsa_sparse_attention",
        "moe_route",
        "moe_matmul",
        "moe_combine",
        "matmul",
        "sample",
        "speculative_draft",
    } <= tape_ops

    # 2. Lower generically from ShapeTape -> Stage Image IR v2
    portable = lower_tape_to_stage_ir(tape, manifest, first=0, last=8, context=4096)
    assert portable["format"] == FORMAT_V2
    assert portable["speculative"]["mode"] == "dflash"
    assert portable["speculative"]["draftCount"] == 3
    assert portable["tapeSummary"]["nodes"] == len(tape.nodes)
    validate_stage_image(portable)

    # 3. Link to both Metal and Vulkan using the unified kernel registry
    metal = link_stage_image(portable, target="metal")
    vulkan = link_stage_image(portable, target="vulkan")
    assert metal["target"] == "metal-ir-v2"
    assert vulkan["target"] == "vulkan-ir-v2"
    validate_stage_image(metal)
    validate_stage_image(vulkan)


def test_unified_shapetape_and_arena_allocator_for_training_and_inference():
    from ygaraty.backends.webgpu.graph import ShapeTape as WebgpuShapeTape
    from ygaraty.compiler.arena import allocate_arena
    from ygaraty.compiler.shapes import ShapeTape as CompilerShapeTape
    from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir
    from ygaraty.models.qwen import build_qwen4_tape

    # Single unified ShapeTape across compiler and webgpu
    assert WebgpuShapeTape is CompilerShapeTape

    # 1. Inference ShapeTape: persistent KV/DeltaNet states stay pinned, intermediates alias
    manifest = _mock_qwen4_manifest(layers=8, context=4096)
    inf_tape = build_qwen4_tape(manifest, first=0, last=8, context=4096)
    assert len(inf_tape.states) == 8  # 6 DeltaNet + 2 Q8_0 KV states
    img = lower_tape_to_stage_ir(inf_tape, manifest, first=0, last=8, context=4096)
    assert img["tapeSummary"]["states"] == 8
    assert img["arena"]["aliasedBytes"] < img["arena"]["unaliasedBytes"]
    assert img["arena"]["reuseRatio"] > 2.0

    # 2. Training ShapeTape (forward + backward): parameters stay pinned, activations alias
    tr_tape = CompilerShapeTape()
    x = tr_tape.declare("x", (4, 16), {"kind": "zeros"})
    w1 = tr_tape.declare("w1", (16, 16), {"kind": "zeros"}, parameter=True)
    w2 = tr_tape.declare("w2", (16, 16), {"kind": "zeros"}, parameter=True)
    w3 = tr_tape.declare("w3", (16, 8), {"kind": "zeros"}, parameter=True)
    h1 = tr_tape.relu(tr_tape.matmul(x, w1))
    h2 = tr_tape.relu(tr_tape.matmul(h1, w2))
    loss = tr_tape.sum(tr_tape.matmul(h2, w3))
    tr_tape.backward(loss)

    tr_arena = allocate_arena(tr_tape)
    assert "w1" not in tr_arena.assignments and "w2" not in tr_arena.assignments
    assert tr_arena.aliased_bytes < tr_arena.unaliased_bytes
    assert tr_arena.saved_bytes > 0


def test_serial_decode_planner_shifts_qwen38_27b_layers_to_faster_m5():
    from ygaraty.models.qwen import preset_manifest

    manifest = preset_manifest("qwen3.8-27b", context=2048)
    profile = extract_gguf_profile(manifest, context=2048)
    amd = WorkerProfile(
        name="amd-680m",
        memory_budget_bytes=12 * GIB,
        bandwidth_gb_s=58.0,
        backend="vulkan",
    )
    m5 = WorkerProfile(
        name="apple-m5",
        memory_budget_bytes=int(14.5 * GIB),
        bandwidth_gb_s=153.0,
        backend="metal",
    )
    serial_plan = plan_distributed_stages(profile, [amd, m5], requested_slots=1)
    pipelined_plan = plan_distributed_stages(
        profile, [amd, m5], requested_slots=1, serial_decode=False
    )
    assert serial_plan.fits_all is True
    assert serial_plan.metadata["serial_decode"] is True
    assert serial_plan.bounds[1] <= pipelined_plan.bounds[1]
    assert serial_plan.estimated_tok_s >= pipelined_plan.estimated_tok_s
