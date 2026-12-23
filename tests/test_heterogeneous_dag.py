"""Tests for Part B: ExecutionDAG heterogeneous planner and remote vision worker protocol."""

from __future__ import annotations

import base64
import struct
import unittest
import zlib
from types import SimpleNamespace

import numpy as np

from ygaraty.backends.native.resolution import vision_stage_recipe
from ygaraty.compiler.gguf_planner import (
    GIB,
    MIB,
    ExecutionDAG,
    LayerProfile,
    ModelProfile,
    StageEdge,
    StageNode,
    WorkerProfile,
    plan_execution_dag,
)
from ygaraty.multimodal import (
    MmprojConfig,
    RemoteVisionClient,
    pack_vision_patches_packet,
    unpack_vision_embeddings_reply,
)


def _sample_profile() -> ModelProfile:
    layers = tuple(
        LayerProfile(
            index=i,
            kind="recurrent" if (i % 4 != 3) else "full",
            trunk_bytes=180 * MIB,
            moe_bytes=200 * MIB,
            kv_per_slot_bytes=8 * MIB,
            active_weight_bytes=210 * MIB,
        )
        for i in range(16)
    )
    return ModelProfile(
        family="qwen4",
        layers=layers,
        embed_bytes=512 * MIB,
        head_bytes=512 * MIB,
        ple_bytes=0,
        drafter_bytes=0,
        context=8192,
        vocab=248320,
        hidden=2048,
        top_k=8,
        experts=64,
    )


def _make_png(w: int = 32, h: int = 32) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = (b"\x00" + b"\x80\x40\xc0" * w) * h
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class HeterogeneousDagTests(unittest.TestCase):
    def test_plan_execution_dag_three_node_cluster(self):
        profile = _sample_profile()
        amd = WorkerProfile(memory_budget_bytes=16 * GIB, bandwidth_gb_s=60.0, backend="vulkan", name="Radeon 680M")
        m5 = WorkerProfile(memory_budget_bytes=20 * GIB, bandwidth_gb_s=153.0, backend="metal", name="Apple M5")
        m1 = WorkerProfile(memory_budget_bytes=12 * GIB, bandwidth_gb_s=68.0, backend="metal", name="Apple M1")

        dag = plan_execution_dag(
            profile,
            workers=[amd, m5],
            spare_workers=[m1],
            vision_bytes=900 * MIB,
            vision_preference="worker",
            audio_bytes=300 * MIB,
            drafter_bytes=550 * MIB,
        )
        topo = [n.node_id for n in dag.topological_order()]
        self.assertEqual(set(topo), {"vision-0", "audio-0", "drafter-0", "llm-0", "llm-1"})
        self.assertLess(topo.index("vision-0"), topo.index("llm-0"))
        self.assertLess(topo.index("audio-0"), topo.index("llm-0"))
        self.assertLess(topo.index("drafter-0"), topo.index("llm-0"))
        self.assertLess(topo.index("llm-0"), topo.index("llm-1"))

        waves = [[n.node_id for n in w] for w in dag.parallel_waves()]
        self.assertEqual(waves[0], ["vision-0", "audio-0", "drafter-0"])
        self.assertEqual(waves[1], ["llm-0"])
        self.assertEqual(waves[2], ["llm-1"])

        nodes = dag.node_map()
        self.assertEqual(nodes["vision-0"].worker_name, "Apple M1")
        self.assertEqual(nodes["vision-0"].backend, "metal")
        self.assertEqual(nodes["audio-0"].worker_name, "Apple M1")
        self.assertEqual(nodes["drafter-0"].worker_name, "Apple M1")

        as_dict = dag.to_dict()
        self.assertEqual(as_dict["waves"], waves)
        self.assertEqual(len(as_dict["edges"]), 4)

    def test_execution_dag_rejects_cycles(self):
        profile = _sample_profile()
        m5 = WorkerProfile(memory_budget_bytes=20 * GIB, bandwidth_gb_s=153.0, backend="metal", name="Apple M5")
        base_dag = plan_execution_dag(profile, [m5])
        n0 = StageNode("a", "llm", 0, "m5", "metal", (0, 8))
        n1 = StageNode("b", "llm", 0, "m5", "metal", (8, 16))
        cyclic = ExecutionDAG(
            model_name="cyclic",
            nodes=(n0, n1),
            edges=(StageEdge("a", "b", "activations"), StageEdge("b", "a", "activations")),
            llm_plan=base_dag.llm_plan,
        )
        with self.assertRaises(ValueError):
            cyclic.topological_order()
        with self.assertRaises(ValueError):
            cyclic.parallel_waves()

    def test_remote_vision_client_wire_roundtrip(self):
        cfg = MmprojConfig(
            projector_type="qwen3vl_merger",
            has_vision=True,
            has_audio=False,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            hidden_size=768,
            intermediate_size=3072,
            num_layers=12,
            num_heads=12,
            projection_dim=1024,
            eps=1e-6,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            min_pixels=1024,
            max_pixels=1003520,
            use_gelu=True,
            use_rms_norm=False,
        )
        captured = {}

        def fake_dispatch(packet: bytes) -> bytes:
            n_patches, grid_h, grid_w, patch_dim = struct.unpack("<4I", packet[:16])
            captured["header"] = (n_patches, grid_h, grid_w, patch_dim)
            self.assertEqual(len(packet), 16 + n_patches * patch_dim * 4)
            n_merged = n_patches // 4
            return np.full((n_merged, cfg.projection_dim), 3.25, dtype="<f4").tobytes()

        client = RemoteVisionClient(cfg, fake_dispatch)
        uri = f"data:image/png;base64,{base64.b64encode(_make_png(32, 32)).decode()}"
        embs, grid = client.encode_image(uri)
        self.assertEqual(grid, (1, 2, 2))
        self.assertEqual(captured["header"], (4, 2, 2, 3 * 16 * 16))
        self.assertEqual(embs.shape, (1, 1024))
        np.testing.assert_allclose(embs, 3.25, atol=1e-5)

        # Direct packet helpers validation
        bad_patches = np.zeros((4, 3 * 2 * 16 * 16), dtype=np.float32)
        pkt = pack_vision_patches_packet(bad_patches, (1, 2, 2))
        self.assertEqual(len(pkt), 16 + 4 * 768 * 4)
        with self.assertRaises(ValueError):
            unpack_vision_embeddings_reply(b"short", n_patches=4, spatial_merge_size=2, projection_dim=1024)

    def test_vision_stage_recipe_validation(self):
        with self.assertRaises(ValueError):
            vision_stage_recipe(SimpleNamespace(mmproj_path=None), backend="metal")
        with self.assertRaises(ValueError):
            vision_stage_recipe(SimpleNamespace(mmproj_path="/tmp/mmproj.gguf"), backend="wgpu")


if __name__ == "__main__":
    unittest.main()
