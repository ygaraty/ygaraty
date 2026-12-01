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
