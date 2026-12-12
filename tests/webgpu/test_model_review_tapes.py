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
    r_27b = audit_qwen35_preset("qwen3.8-27b")

    assert r_08.m5_fits_single and r_s5.m5_fits_single and r_9b.m5_fits_single and r_27b.m5_fits_single
    assert r_08.amd_fits_single and r_s5.amd_fits_single and r_9b.amd_fits_single
    assert not r_27b.amd_fits_single
    # Smaller models must have strictly higher single-worker tok/s ceilings
    assert r_08.m5_ceiling_tok_s > r_s5.m5_ceiling_tok_s > r_9b.m5_ceiling_tok_s > r_27b.m5_ceiling_tok_s
    # Projection fusion cuts ~35-45% of per-token GPU dispatches
    for report in (r_08, r_s5, r_9b, r_27b):
        assert report.dispatch_reduction_pct > 30.0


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


def test_p1_tensor_prefill_covers_q4k_q5k_q6k_and_residuals_across_models():
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    # Add a Q5_K residual tensor to verify Q4_K, Q5_K, and Q6_K all route to q35_tensor_*
    for name in ("qwen3.5-0.8b", "s5-nano", "qwen3.5-9b"):
        manifest = preset_manifest(name, context=2048)
        in_dim = manifest["config"]["vh"] * manifest["config"]["dh"]
        manifest["tensors"]["blk.0.ssm_out.weight"]["kind"] = "Q5_K"
        manifest["tensors"]["blk.0.ssm_out.weight"]["nbytes"] = (
            manifest["config"]["hidden"] * (in_dim // 256) * 176
        )
        img = compile_qwen35_direct_stage(
            manifest,
            0,
            manifest["config"]["layers"],
            target="metal",
            fuse_projections=False,
            tensor_prefill=True,
        )
        validate_stage_image(img)
        assert {"32", "64", "128", "256", "512"} <= set(img["prefillTiles"])
        assert "prefillHead" in img
        sample_cmd = img["prefillHead"][0]["commands"][-1]
        assert sample_cmd["op"] == "sample" and "argmaxBinding" in sample_cmd
        assert img["prefillHead"][0]["commands"][0]["pushPatches"] == [
            {"word": 6, "var": "seq_len"}
        ]
        tile32 = img["prefillTiles"]["32"][0]["commands"]
        tile64 = img["prefillTiles"]["64"][0]["commands"]
        tile512 = img["prefillTiles"]["512"][0]["commands"]
        kernels = {
            img["shaders"][img["bindings"][c["binding"]][0]]["kernel"]
            for c in tile32
        }
        kernels64 = {
            img["shaders"][img["bindings"][c["binding"]][0]]["kernel"]
            for c in tile64
        }
        kernels512 = {
            img["shaders"][img["bindings"][c["binding"]][0]]["kernel"]
            for c in tile512
        }
        assert {"q35_tensor_q4k", "q35_tensor_q5k", "q35_tensor_q6k"} <= kernels
        assert {
            "q35_tensor64_q4k",
            "q35_tensor64_q5k",
            "q35_tensor64_q6k",
            "q35_rms_norm_f16",
            "q35_silu_mul_f16",
            "q35_delta_batch",
            "q35_qk_batch",
            "q35_attention_tile_batch",
            "q35_attention_merge_batch",
        } <= kernels64
        assert {
            "q35_tensor128_q4k",
            "q35_tensor128_q5k",
            "q35_tensor128_q6k",
        } <= kernels512

        # P9: Fused decode + tensor prefill coexist in one Stage Image
        fused_img = compile_qwen35_direct_stage(
            manifest,
            0,
            manifest["config"]["layers"],
            target="metal",
            fuse_projections=True,
            tensor_prefill=True,
        )
        validate_stage_image(fused_img)
        fused_decode_kernels = {
            fused_img["shaders"][fused_img["bindings"][c["binding"]][0]]["kernel"]
            for c in fused_img["programs"][0][0]["commands"]
            if "binding" in c
        }
        assert {"fused_qkv_gate_ab", "fused_gate_up_swiglu"} <= fused_decode_kernels
        assert len(fused_img["programs"][0][0]["commands"]) < len(
            img["programs"][0][0]["commands"]
        )
        # Batched P3+P4 keeps an entire 64-token tile under 450 dispatches
        assert len(tile64) < 450
        # P5: 2K-context decode uses zero-barrier SIMD tiled attention
        decode_kernels = {
            img["shaders"][img["bindings"][c["binding"]][0]]["kernel"]
            for c in img["programs"][0][0]["commands"]
            if "binding" in c
        }
        assert {"q35_attention_tile", "q35_attention_merge"} <= decode_kernels
        assert "q35_attention" not in decode_kernels
        # No residual down-projection falls back to scalar row-by-row kernels in the 32-token tile
        assert not (
            kernels
            & {"down_residual_add", "down_residual_add_q4k", "down_residual_add_q5k"}
        )


def test_mixed_08b_projection_dispatches_match_metal_abi():
    manifest = preset_manifest("qwen3.5-0.8b")
    tensors = manifest["tensors"]
    kinds = {"attn_qkv": ("Q5_K", 176, 256), "ssm_alpha": ("Q8_0", 34, 32),
             "ssm_beta": ("Q8_0", 34, 32), "ssm_out": ("Q5_K", 176, 256)}
    for role, (kind, size, block) in kinds.items():
        weight = tensors[f"blk.0.{role}.weight"]
        rows, cols = weight["shape"]
        weight.update(kind=kind, nbytes=rows * (cols // block) * size)

    def commands(fused):
        tape = build_qwen35_tape(manifest, 0, 1, fuse_projections=fused)
        ir = lower_tape_to_stage_ir(tape, manifest, first=0, last=1)
        image = link_stage_image(ir, target="metal")
        for cmd in image["programs"][0][0]["commands"]:
            shader, buffers = image["bindings"][cmd["binding"]]
            yield image["shaders"][shader]["entry"], cmd, buffers

    fused = list(commands(True))
    _, dispatch, bindings = next(c for c in fused if c[0] == "q4k_delta_fused")
    rows = [tensors[f"blk.0.{name}.weight"]["shape"][0]
            for name in ("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta")]
    assert dispatch["grid"] == [(sum(rows) + 3) // 4, 1, 1]
    assert dispatch["push"] == [0, manifest["config"]["hidden"], *rows[:3], 1, 0, 0]
    assert bindings[5] >= sum(rows) * 4
    assert "q5k_down_res" in {entry for entry, _, _ in fused}

    separate = [c for c in commands(False) if c[0].startswith("gemv_")][:4]
    assert [entry for entry, _, _ in separate] == [
        "gemv_Q5_K", "gemv_Q4_K", "gemv_Q8_0", "gemv_Q8_0"
    ]
    for i, (_, cmd, buffers) in enumerate(separate):
        assert buffers[-2:] == [4 * sum(rows[:i]), 4 * rows[i]]
        assert cmd["push"][0] == rows[i]


def test_metal_recurrent_abi_and_attention_state():
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    manifest = preset_manifest("qwen3.5-0.8b", context=128)
    img = compile_qwen35_direct_stage(manifest, 0, 4)
    commands = {}
    for cmd in img["programs"][0][0]["commands"]:
        idx, entries = img["bindings"][cmd["binding"]]
        desc = img["shaders"][idx]
        assert desc["sourceFile"] in img["metalSources"]
        commands.setdefault(desc["entry"], (cmd, entries))
    delta, buffers = commands["q35_delta"]
    assert delta["grid"] == [16, 1, 1]
    assert delta["push"] == [16, 16, 128, 0]
    assert [img["buffers"][i]["gguf"]["tensor"] for i in buffers[6:15:3]] == [
        "blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight"
    ]
    assert buffers[3] in img["reset"]
    assert buffers[-1] >= 16*128*4
    conv, buffers = commands["q35_conv"]
    assert conv["push"][:2] == [6144, 4]
    assert buffers[3] in img["reset"]
    assert img["buffers"][buffers[6]]["gguf"]["tensor"] == "blk.0.ssm_conv1d.weight"
    for name in ("q35_qk", "q35_attention"):
        assert commands[name][0]["pushPatches"] == [{"word":3, "var":"position"}]


def test_direct_s5_decode_excludes_nextn_prediction_block(tmp_path, monkeypatch):
    from ygaraty.backends.webgpu.checkpoints import gguf_remote
    from ygaraty.models.qwen import inspect_qwen35_gguf

    fields = dict(block_count=33, nextn_predict_layers=1, embedding_length=2560,
                  feed_forward_length=9216, **{"attention.head_count":16, "attention.head_count_kv":4})
    header = gguf_remote.Header(version=3, metadata=fields)
    monkeypatch.setattr(gguf_remote, "read_split_headers", lambda _: header)
    cfg = inspect_qwen35_gguf(tmp_path / "s5.gguf")["config"]
    assert cfg["layers"] == len(cfg["recurrent"]) == 32
    assert cfg["recurrent"][-1] is False


def test_9b_q4k_embedding_and_separate_q6k_output():
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    manifest = preset_manifest("qwen3.5-9b", context=128)
    embedding = manifest["tensors"]["token_embd.weight"]
    rows, hidden = embedding["shape"]
    row_bytes = hidden // 256 * 144
    embedding.update(kind="Q4_K", nbytes=rows * row_bytes)
    image = compile_qwen35_direct_stage(manifest, 0, manifest["config"]["layers"])
    dispatches = {}
    for cmd in image["programs"][0][0]["commands"]:
        if "binding" in cmd:
            shader, buffers = image["bindings"][cmd["binding"]]
            dispatches[image["shaders"][shader]["entry"]] = cmd, buffers
    cmd, buffers = dispatches["embed_q4k"]
    assert cmd["push"][:2] == [hidden, row_bytes]
    assert image["buffers"][buffers[3]]["gguf"]["tensor"] == "token_embd.weight"
    assert image["buffers"][dispatches["gemv_Q6_K"][1][0]]["gguf"]["tensor"] == "output.weight"


def test_long_metal_attention_dispatches_and_buffer_size():
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    manifest = preset_manifest("s5-nano", context=32768)
    image = compile_qwen35_direct_stage(manifest, 0, 4)
    entries = {}
    for command in image["programs"][0][0]["commands"]:
        shader, buffers = image["bindings"][command["binding"]]
        entries[image["shaders"][shader]["entry"]] = command, buffers
    tile, tile_buffers = entries["q35_attention_tile"]
    merge, merge_buffers = entries["q35_attention_merge"]
    tiles, heads, _ = tile["grid"]
    assert tiles * tile["push"][-1] == 32768
    assert merge["grid"] == [heads, 1, 1]
    assert tile_buffers[6] == merge_buffers[3]
    assert tile_buffers[8] == heads * tiles * (256 + 4) * 4
    assert tile["pushPatches"] == merge["pushPatches"] == [{"word": 3, "var": "position"}]
    assert "q35_attention" not in entries


def test_prefill_progress_updates_only_for_the_active_prompt():
    from types import SimpleNamespace
    from queue import SimpleQueue
    from ygaraty.backends.webgpu._legacy.conversations import Conversations

    chats = Conversations(SimpleNamespace(epoch=2), slots=1)
    events = SimpleQueue()
    turn = dict(generation=7, processed=0, prompt_size=32640, tokens=[], events=events)
    chats.active[0] = turn
    progress = dict(conv=0, epoch=2, generation=7, processed=16000)
    chats.prefill_progress(progress)
    assert events.get_nowait() == {"prefill_tokens": 16000}
    for change in ({}, {"conv": 1}, {"epoch": 1}, {"generation": 6}, {"processed": 40000}):
        chats.prefill_progress({**progress, **change})
    turn["tokens"].append(42)
    chats.prefill_progress({**progress, "processed": 32000})
    assert events.empty()


def test_extended_manifest_preserves_source_and_checks_weight_identity(tmp_path, monkeypatch):
    import json
    from ygaraty.backends.native import qwen35_context

    manifest = {"config": {"layers": 24}, "embed": {}, "layers": [], "head": {}}
    files = {"embed": {"length": 11, "sha256": "a" * 64}}
    source = {"options": {"capacity": 16384}, "stages": [{
        "manifest": manifest, "fixture": {"max_positions": 16384}}], "files": files}
    digest = qwen35_context.stage_identity(manifest, {"embed": [11, "a" * 64]})
    monkeypatch.setitem(qwen35_context.VERIFIED, "fixture", digest)
    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps(source))
    derived = qwen35_context.write_extended_manifest(bundle, "fixture")
    assert json.loads(derived.read_text())["stages"][0]["fixture"] == {
        "max_positions": 32768, "metal_tape_only": True}
    assert json.loads(bundle.read_text()) == source
    files["embed"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="changed"):
        qwen35_context.extended_manifest(source, "fixture")


@pytest.mark.parametrize(("name", "layers"), [("qwen3.5-0.8b", 24), ("qwen3.5-9b", 32)])
def test_unfused_prefill_uses_four_projection_rows_and_ordered_positions(name, layers):
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    model = preset_manifest(name, context=32768)
    image = compile_qwen35_direct_stage(model, 0, layers, target="metal", fuse_projections=False)
    batch = image["prefillFour"][0]["commands"]
    indices = set()
    for cmd in batch:
        shader, entries = image["bindings"][cmd["binding"]]
        for buf, offset, length in zip(entries[::3], entries[1::3], entries[2::3]):
            assert offset + length <= image["buffers"][buf]["size"]
        entry = image["shaders"][shader]["entry"]
        if entry.startswith("gemv_"):
            assert cmd["grid"][1] == cmd["push"][3] == 4
            assert cmd["push"][5] >= cmd["push"][0]
        if layers == 32 and entry.endswith("_down_res"):
            assert cmd["grid"][1] == 4 and cmd["push"][3] >= cmd["push"][1]
        if entry == "q35_attention_tile":
            indices.add(cmd["pushPatches"][0]["offset"])
        assert image["logits"] not in entries[::3]
    assert indices == {0, 1, 2, 3}
    assert image["programs"][0][0]["commands"][-1]["op"] == "sample"


@pytest.mark.parametrize("width", (4, 16, 32, 64))
def test_9b_weight_tiles_keep_prompt_rows_and_decode_separate(width):
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    model = preset_manifest("qwen3.5-9b", context=2048)
    image = compile_qwen35_direct_stage(model, 0, 32, fuse_projections=False, projection_tile=width)
    plans = {4: image["prefillFour"], **{int(n): p for n, p in image.get("prefillTiles", {}).items()}}
    assert set(plans) == {4, min(width, 32), width}
    for size, batches in plans.items():
        tiled = []
        offsets = set()
        for cmd in batches[0]["commands"]:
            shader, entries = image["bindings"][cmd["binding"]]
            if image["shaders"][shader]["entry"] == "q35_prefill_q4k":
                tiled.append(cmd)
                rows, _, _, tokens, _, stride, *_ = cmd["push"]
                assert tokens == size and cmd["grid"] == [rows, 1, 1]
                assert entries[-1] >= ((size - 1) * stride + rows) * 4
            offsets.update(p["offset"] for p in cmd.get("pushPatches", []) if "offset" in p)
        assert tiled and offsets == set(range(size))
    for cmd in image["programs"][0][0]["commands"]:
        if "binding" in cmd:
            shader, _ = image["bindings"][cmd["binding"]]
            assert image["shaders"][shader]["entry"] != "q35_prefill_q4k"


def test_tensor_prefill_uses_full_tiles_and_keeps_gemv_for_the_tail():
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    model = preset_manifest("qwen3.5-9b", context=2048)
    image = compile_qwen35_direct_stage(model, 0, 32, fuse_projections=False, tensor_prefill=True)
    for width, program in [(4, image["prefillFour"]), (32, image["prefillTiles"]["32"])]:
        tensor_count = 0
        for batch in program:
            for cmd in batch["commands"]:
                shader, entries = image["bindings"][cmd["binding"]]
                if image["shaders"][shader]["entry"] == "q35_tensor_q4k":
                    rows, cols, _, tokens, _, stride, *_ = cmd["push"]
                    assert rows % 32 == cols % 256 == 0
                    assert tokens == width and cmd["grid"] == [rows // 32, width // 32, 1]
                    assert entries[-1] >= ((tokens - 1) * stride + rows) * 4
                    tensor_count += 1
        assert bool(tensor_count) == (width == 32)


def test_norm_folded_decode_and_multi_token_speculative_verify_1_and_2_stage():
    from ygaraty.models.qwen import compile_qwen35_direct_stage

    model = preset_manifest("qwen3.8-27b", context=2048)
    # Mixed Q6_K attn_v (as in Q4_K_M GGUFs) still fuses cleanly into fused_norm_attn_qkv
    v_tensor = model["tensors"]["blk.3.attn_v.weight"]
    v_rows, v_cols = v_tensor["shape"]
    v_tensor.update(kind="Q6_K", nbytes=v_rows * (v_cols // 256) * 210)

    plain = compile_qwen35_direct_stage(model, 0, 64, target="metal", fold_rms_norm=False)
    folded = compile_qwen35_direct_stage(
        model,
        0,
        64,
        target="metal",
        fold_rms_norm=True,
        tensor_prefill=True,
        verify_drafts=4,
    )
    validate_stage_image(folded)

    # Folding 128 layer RMSNorms removes exactly 128 dispatches beyond projection fusion
    plain_cmds = plain["programs"][0][0]["commands"]
    folded_cmds = folded["programs"][0][0]["commands"]
    assert len(plain_cmds) - len(folded_cmds) == 128

    folded_kernels = {
        folded["shaders"][folded["bindings"][c["binding"]][0]]["kernel"]
        for c in folded_cmds
        if "binding" in c
    }
    assert {
        "fused_norm_qkv_gate_ab",
        "fused_norm_attn_qkv",
        "fused_norm_gate_up_swiglu",
    } <= folded_kernels

    # Speculative verify block has 4 checkpoints across 48 linear layers (96 state buffers)
    v = folded["verify"]
    assert v["maxDrafts"] == 4 and v["maxTokens"] == 5
    assert v["tokensBuffer"] is not None and v["ckptBuffer"] is not None
    assert len(v["rollback"]) == 48 * 2

    # 2-worker [0, 14) Vulkan + [14, 64) Metal split with verify_drafts=4
    vk_a = compile_qwen35_direct_stage(
        model, 0, 14, target="vulkan", fold_rms_norm=True,
        tensor_prefill=True, projection_tile=64, verify_drafts=4,
    )
    mtl_b = compile_qwen35_direct_stage(
        model, 14, 64, target="metal", fold_rms_norm=True,
        tensor_prefill=True, projection_tile=64, verify_drafts=4,
    )
    validate_stage_image(vk_a)
    validate_stage_image(mtl_b)
    assert vk_a["verify"]["tokensBuffer"] is None
    assert len(vk_a["verify"]["rollback"]) == 11 * 2  # 11 linear layers in [0, 14)
    assert mtl_b["verify"]["tokensBuffer"] is not None
    assert len(mtl_b["verify"]["rollback"]) == 37 * 2  # 37 linear layers in [14, 64)


def test_qwen3moe_coder_30b_tape_1_and_2_stage_metal_and_vulkan():
    from ygaraty.models.qwen import compile_qwen3moe_direct_stage

    layers = 48
    hidden = 2048
    heads = 32
    kv_heads = 4
    head_dim = 128
    experts = 128
    top_k = 8
    expert_ffn = 768
    vocab = 151936

    q4k_row = lambda cols: (cols // 256) * 144  # noqa: E731
    q6k_row = lambda cols: (cols // 256) * 210  # noqa: E731

    tensors = {
        "token_embd.weight": {
            "kind": "Q4_K",
            "shape": [vocab, hidden],
            "nbytes": vocab * q4k_row(hidden),
        },
        "output_norm.weight": {
            "kind": "F32",
            "shape": [hidden],
            "nbytes": hidden * 4,
        },
        "output.weight": {
            "kind": "Q6_K",
            "shape": [vocab, hidden],
            "nbytes": vocab * q6k_row(hidden),
        },
    }
    for lyr in range(layers):
        p = f"blk.{lyr}."
        v_kind = "Q6_K" if lyr % 2 else "Q4_K"
        d_kind = "Q6_K" if lyr % 2 else "Q4_K"
        v_rb = q6k_row(hidden) if v_kind == "Q6_K" else q4k_row(hidden)
        d_rb = q6k_row(expert_ffn) if d_kind == "Q6_K" else q4k_row(expert_ffn)
        tensors[p + "attn_norm.weight"] = {"kind": "F32", "shape": [hidden], "nbytes": hidden * 4}
        tensors[p + "attn_q.weight"] = {
            "kind": "Q4_K", "shape": [heads * head_dim, hidden], "nbytes": (heads * head_dim) * q4k_row(hidden)
        }
        tensors[p + "attn_k.weight"] = {
            "kind": "Q4_K", "shape": [kv_heads * head_dim, hidden], "nbytes": (kv_heads * head_dim) * q4k_row(hidden)
        }
        tensors[p + "attn_v.weight"] = {
            "kind": v_kind, "shape": [kv_heads * head_dim, hidden], "nbytes": (kv_heads * head_dim) * v_rb
        }
        tensors[p + "attn_q_norm.weight"] = {"kind": "F32", "shape": [head_dim], "nbytes": head_dim * 4}
        tensors[p + "attn_k_norm.weight"] = {"kind": "F32", "shape": [head_dim], "nbytes": head_dim * 4}
        tensors[p + "attn_output.weight"] = {
            "kind": "Q4_K", "shape": [hidden, heads * head_dim], "nbytes": hidden * q4k_row(heads * head_dim)
        }
        tensors[p + "ffn_norm.weight"] = {"kind": "F32", "shape": [hidden], "nbytes": hidden * 4}
        tensors[p + "ffn_gate_inp.weight"] = {
            "kind": "F32", "shape": [experts, hidden], "nbytes": experts * hidden * 4
        }
        tensors[p + "ffn_gate_exps.weight"] = {
            "kind": "Q4_K", "shape": [experts, expert_ffn, hidden],
            "nbytes": experts * expert_ffn * q4k_row(hidden),
        }
        tensors[p + "ffn_up_exps.weight"] = {
            "kind": "Q4_K", "shape": [experts, expert_ffn, hidden],
            "nbytes": experts * expert_ffn * q4k_row(hidden),
        }
        tensors[p + "ffn_down_exps.weight"] = {
            "kind": d_kind, "shape": [experts, hidden, expert_ffn],
            "nbytes": experts * hidden * d_rb,
        }

    manifest = {
        "paths": ["Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"],
        "config": {
            "family": "qwen3moe",
            "layers": layers,
            "hidden": hidden,
            "intermediate": top_k * 2 * expert_ffn,
            "expert_ffn": expert_ffn,
            "experts": experts,
            "top_k": top_k,
            "norm_topk": True,
            "hc": 1,
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "rope_base": 10000000.0,
            "rotary": 128,
            "eps": 1e-6,
            "vocab": vocab,
            "tied_embeddings": False,
            "context": 2048,
            "recurrent": [False] * layers,
        },
        "tensors": tensors,
    }

    full_mtl = compile_qwen3moe_direct_stage(
        manifest, 0, 48, target="metal", context=2048, tensor_prefill=True
    )
    validate_stage_image(full_mtl)
    assert "qwen3moe_decode.metal" in full_mtl["metalSources"]
    assert "q3moe_tensor_prefill.metal" in full_mtl["metalSources"]
    assert {"32", "64", "128", "256"}.issubset(full_mtl["prefillTiles"])
    assert "prefillHead" in full_mtl
    # 1 embed + 48 * 9 dispatches/layer + 3 head ops (rms_norm + lm_head + sample) = 436 commands
    assert len(full_mtl["programs"][0][0]["commands"]) == 1 + 48 * 9 + 3

    vk_a = compile_qwen3moe_direct_stage(
        manifest, 0, 24, target="vulkan", context=2048, projection_tile=64, tensor_prefill=True
    )
    mtl_b = compile_qwen3moe_direct_stage(
        manifest, 24, 48, target="metal", context=2048, projection_tile=64, tensor_prefill=True
    )
    validate_stage_image(vk_a)
    validate_stage_image(mtl_b)

