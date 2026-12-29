from concurrent.futures import ThreadPoolExecutor
import hashlib
from unittest.mock import MagicMock, patch

import pytest

from ygaraty.backends.native.auto_agent import cached, resolve


def test_editing_packed_recorder_invalidates_only_packed_cache(tmp_path, monkeypatch):
    from ygaraty.backends.native import auto_agent

    native = tmp_path / "ygaraty/backends/native"
    native.mkdir(parents=True)
    recorder = tmp_path / "ygaraty/compiler/packed_stage.mjs"
    recorder.parent.mkdir()
    monkeypatch.setattr(auto_agent, "ROOT", native)
    recorder.write_text("export const version = 1;")
    packed = auto_agent.source_key("packed")
    dense = auto_agent.source_key("dense")
    recorder.write_text("export const version = 2;")
    assert auto_agent.source_key("packed") != packed
    assert auto_agent.source_key("dense") == dense


def test_cache_concurrency_corruption_and_failed_build(tmp_path):
    calls = []
    def build(path):
        calls.append(path)
        path.write_bytes(b"verified")
    def get(_):
        return cached(tmp_path, "stage.json", build)
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(get, range(2))
    assert first == second and len(calls) == 1
    first.write_bytes(b"corrupt")
    def fail(path):
        path.write_bytes(b"partial")
        raise ValueError("interrupted")
    with pytest.raises(ValueError, match="interrupted"):
        cached(tmp_path, "stage.json", fail)
    assert get(0).read_bytes() == b"verified" and len(calls) == 2


def test_discovery_requires_matching_digest_and_does_not_follow_redirects():
    connection = MagicMock()
    reply = connection.getresponse.return_value
    reply.status = 200
    reply.read.return_value = b'{"version":1}'
    reply.getheader.return_value = "invalid"
    with patch("http.client.HTTPConnection", return_value=connection):
        with pytest.raises(ValueError, match="SHA-256"):
            resolve("http://localhost:8000/#key=sample")
        reply.getheader.return_value = hashlib.sha256(reply.read.return_value).hexdigest()
        assert resolve("http://localhost:8000/#key=sample")[0] == {"version":1}
        reply.status = 302
        with pytest.raises(ValueError, match="302"):
            resolve("http://localhost:8000/#key=sample")
    assert connection.request.call_count == 3
    connection.request.assert_called_with("GET", "/api/native-stage", headers={"X-Key":"sample"})


def test_resolution_skips_occupied_packed_stages_and_returns_only_assigned_weights():
    from threading import RLock
    from types import SimpleNamespace

    from ygaraty.backends.native.resolution import stage_recipe

    fixture = dict(route="relay", conversations=1, kv="f16", wire="f32", max_positions=256, max_tokens=32)
    manifest = dict(plan={"family": "qwen35"}, config=dict(layers=32, hidden=4096, intermediate=12288))
    roster = SimpleNamespace(lock=RLock(), records={"worker": {"slot": 0, "state": "ready"}})
    engine = SimpleNamespace(
        stages=[dict(layers=[0, 16], names=["first"], manifest=manifest, fixture=fixture),
                dict(layers=[16, 32], names=["last"], manifest=manifest, fixture=fixture)],
        state="waiting", files={"first": (None, 0, 5), "last": (None, 0, 6)},
        hashes={"first": "a", "last": "b"}, storage=None, lock=RLock(),
        selftest={"f16": "half", "cases": []}, test_files={"half": b"12"},
        expire_contributors=lambda: None, contributor_roster=lambda: roster,
    )
    recipe = stage_recipe(engine)
    assert (recipe["index"], recipe["target"], recipe["stage"]["layers"]) == (1, "packed", [16, 32])
    assert recipe["files"] == {"last": {"length": 6, "sha256": "b"}}
    assert stage_recipe(engine, "vulkan") == stage_recipe(engine, "wgpu") == recipe
    manifest["config"] = dict(layers=24, hidden=1024, intermediate=3584)
    with pytest.raises(ValueError, match="use --runtime deno-native"):
        stage_recipe(engine, "wgpu")
    assert set(roster.records) == {"worker"}
    roster.records["other"] = {"slot": 1, "state": "loading"}
    with pytest.raises(ValueError, match="No free compatible"):
        stage_recipe(engine)


def test_resolution_resolves_single_worker_qwen38_27b_metal_tape_and_compiles_session_image():
    from threading import RLock
    from types import SimpleNamespace

    from ygaraty.backends.native.resolution import stage_recipe
    from ygaraty.backends.native.tape_stage import compile_session_image
    from ygaraty.compiler.stage_ir import validate_stage_image
    from ygaraty.models.qwen import preset_manifest

    synth = preset_manifest("qwen3.8-27b", context=2048)
    files = {}
    hashes = {}

    def part(name, kind_override=None):
        info = synth["tensors"][name]
        kind = kind_override or info["kind"]
        shape = list(info["shape"])
        if kind == "Q4_K" and info["kind"] != "Q4_K":
            length = shape[0] * (shape[-1] // 256) * 144
        else:
            length = info["nbytes"]
        files[name] = (None, 0, length)
        hashes[name] = f"{len(files):064x}"
        return dict(file=name, kind=kind, shape=shape)

    layers = []
    for i in range(64):
        is_linear = (i % 4) != 3
        names = (
            ("attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight",
             "ffn_up.weight", "ffn_down.weight")
            + (
                ("attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight",
                 "ssm_beta.weight", "ssm_conv1d.weight", "ssm_a",
                 "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight")
                if is_linear
                else ("attn_q.weight", "attn_k.weight", "attn_v.weight",
                      "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight")
            )
        )
        layers.append(dict(
            index=i,
            type="linear" if is_linear else "full",
            tensors={n: part(f"blk.{i}.{n}") for n in names},
        ))

    manifest = dict(
        plan={"family": "qwen35"},
        config=dict(
            layers=64,
            hidden=5120,
            intermediate=17408,
            attention_heads=24,
            attention_kv_heads=4,
            linear_k_heads=16,
            linear_v_heads=48,
        ),
        embed={"chunks": [part("token_embd.weight", kind_override="Q4_K")]},
        head={
            "shared_embedding": False,
            "vocab": synth["tensors"]["output.weight"]["shape"][0],
            "chunks": [part("output.weight")],
            "norm": part("output_norm.weight"),
        },
        layers=layers,
    )
    fixture = dict(
        route="relay", conversations=1, kv="f16", wire="f32",
        max_positions=16384, max_tokens=64,
    )
    roster = SimpleNamespace(lock=RLock(), records={})
    engine = SimpleNamespace(
        stages=[dict(layers=[0, 64], names=list(files), manifest=manifest, fixture=fixture)],
        state="waiting", files=files, hashes=hashes, storage=None, lock=RLock(),
        selftest={"f16": "half", "cases": []}, test_files={"half": b"0" * 64},
        expire_contributors=lambda: None, contributor_roster=lambda: roster,
    )

    recipe = stage_recipe(engine, "metal")
    assert (recipe["target"], recipe["index"], recipe["stages"]) == ("tape", 0, 1)
    assert stage_recipe(engine, "vulkan") == recipe

    with pytest.raises(ValueError, match="Metal or Vulkan contributor"):
        stage_recipe(engine, "wgpu")

    image = compile_session_image(recipe, tensor_prefill=True)
    validate_stage_image(image)
    assert {"32", "64", "128", "256", "512"} <= set(image["prefillTiles"])
    assert "prefillHead" in image

    # Multi-stage [0, 22, 64] Stage A on Vulkan with tensor_prefill=True
    stage_a_files = {c["file"] for c in manifest["embed"]["chunks"]}
    for lyr in layers[:22]:
        stage_a_files.update(t["file"] for t in lyr["tensors"].values())
    stage_a_manifest = dict(
        plan={"family": "qwen35"},
        config=manifest["config"],
        embed=manifest["embed"],
        head=None,
        layers=layers[:22],
    )
    split_engine = SimpleNamespace(
        stages=[
            dict(layers=[0, 22], names=sorted(stage_a_files), manifest=stage_a_manifest, fixture=fixture),
            dict(layers=[22, 64], names=list(files), manifest=manifest, fixture=fixture),
        ],
        state="waiting", files=files, hashes=hashes, storage=None, lock=RLock(),
        selftest={"f16": "half", "cases": []}, test_files={"half": b"0" * 64},
        expire_contributors=lambda: None, contributor_roster=lambda: SimpleNamespace(lock=RLock(), records={}),
    )
    vk_recipe_a = stage_recipe(split_engine, "vulkan")
    assert (vk_recipe_a["target"], vk_recipe_a["index"], vk_recipe_a["stages"]) == ("tape", 0, 2)
    with patch("ygaraty.compiler.kernel_registry.compile_vulkan_spirv_words", return_value=[0x07230203]):
        vk_img_a = compile_session_image(vk_recipe_a, backend="vulkan", tensor_prefill=True)
    validate_stage_image(vk_img_a)
    assert vk_img_a["target"] == "vulkan-ir-v2"
    assert set(vk_img_a["prefillTiles"]) == {"32", "64"}
    assert "prefillHead" not in vk_img_a
    vk_kernels = {s["kernel"] for s in vk_img_a["shaders"]}
    assert {"q35_tensor64_q4k", "q35_tensor64_q6k", "q35_rms_norm_f16", "q35_delta_batch", "q35_qk_batch"} <= vk_kernels

    # WebRTC + draft capabilities on native image profile
    from ygaraty.backends.webgpu._legacy.join_capabilities import matching_stages

    webrtc_fixture = dict(fixture, route="webrtc", draft={"n": 4, "k": 4})
    webrtc_stages = [
        dict(layers=[0, 22], names=sorted(stage_a_files), manifest=stage_a_manifest, fixture=webrtc_fixture),
        dict(layers=[22, 64], names=list(files), manifest=manifest, fixture=webrtc_fixture),
    ]
    base_caps = dict(
        version=1, profile="image", layers=[0, 22], stages=2,
        capacity=16384, chunk=64, native_tape=True,
    )
    assert matching_stages(webrtc_stages, base_caps, "local", files) == set()
    assert matching_stages(
        webrtc_stages, dict(base_caps, webrtc=True, draft=True), "local", files
    ) == {0}


def test_resolution_routes_quantized_s5_nano_single_worker_to_tape():
    from threading import RLock
    from types import SimpleNamespace

    from ygaraty.backends.native.resolution import stage_recipe

    fixture = dict(route="relay", conversations=1, kv="f16", wire="f32", max_positions=4096, max_tokens=64)
    manifest = dict(
        plan={"family": "qwen35"},
        config=dict(layers=32, hidden=2560, intermediate=9216, vocab=151936),
        embed={"chunks": [{"kind": "Q4_K", "file": "emb.bin"}]},
    )
    engine = SimpleNamespace(
        stages=[dict(layers=[0, 32], names=["emb.bin"], manifest=manifest, fixture=fixture)],
        state="waiting",
        files={"emb.bin": (None, 0, 16)},
        hashes={"emb.bin": "a" * 64},
        storage=None,
        lock=RLock(),
        selftest={"f16": "half", "cases": []},
        test_files={"half": b"0" * 16},
        expire_contributors=lambda: None,
        contributor_roster=lambda: SimpleNamespace(lock=RLock(), records={}),
    )
    for backend in ("metal", "vulkan"):
        recipe = stage_recipe(engine, backend)
        assert recipe["target"] == "tape"
        assert recipe["stage"]["layers"] == [0, 32]
