"""Numerical parity and memory-bound tests for TP, ZeRO-1, 1F1B, and Alpa planner."""

import unittest

import numpy as np

from ygaraty.compiler.training_planner import (
    GIB,
    DeviceMesh,
    TrainingModelSpec,
    plan_hybrid_islands,
    plan_inter_op_dp,
)
from ygaraty.training.collectives import (
    CollectiveGroup,
    PipelineStage,
    TensorParallelMLP,
    ZeRO1Adam,
    run_1f1b_step,
)


class DistributedParallelismTests(unittest.TestCase):
    def test_megatron_tp_matches_single_device_exact(self):
        rng = np.random.default_rng(123)
        x = rng.standard_normal((8, 16))
        w1 = rng.standard_normal((16, 32)) * 0.2
        b1 = rng.standard_normal((1, 32)) * 0.1
        w2 = rng.standard_normal((32, 12)) * 0.2
        b2 = rng.standard_normal((1, 12)) * 0.1
        dy = rng.standard_normal((8, 12))

        # Single-device reference
        hp_ref = x @ w1 + b1
        h_ref = np.maximum(hp_ref, 0.0)
        y_ref = h_ref @ w2 + b2
        dw2_ref = h_ref.T @ dy
        db2_ref = dy.sum(axis=0, keepdims=True)
        dh_ref = (dy @ w2.T) * (hp_ref > 0.0)
        dw1_ref = x.T @ dh_ref
        db1_ref = dh_ref.sum(axis=0, keepdims=True)
        dx_ref = dh_ref @ w1.T

        # 4-way Megatron TP
        tp_group = CollectiveGroup(4, dtype_bytes=4)
        tp_mlp = TensorParallelMLP(w1, b1, w2, b2, tp_group)
        y_tp, cache = tp_mlp.forward(x)
        dx_tp, grads = tp_mlp.backward(dy, cache)

        np.testing.assert_allclose(y_tp, y_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(dx_tp, dx_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            np.concatenate(grads["dw1_shards"], axis=1), dw1_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.concatenate(grads["db1_shards"], axis=1), db1_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            np.concatenate(grads["dw2_shards"], axis=0), dw2_ref, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(grads["db2"], db2_ref, rtol=1e-12, atol=1e-12)
        # Exactly 1 forward AllReduce + 1 backward AllReduce
        self.assertEqual(tp_group.stats.all_reduce_calls, 2)

    def test_zero1_adam_matches_single_device_exact(self):
        rng = np.random.default_rng(456)
        w0 = {
            "w1": rng.standard_normal((16, 32)) * 0.1,
            "w2": rng.standard_normal((32, 8)) * 0.1,
        }
        dp = 4
        dp_group = CollectiveGroup(dp, dtype_bytes=4)
        zero1 = ZeRO1Adam(w0, dp_group, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8)

        # Verify 4x optimizer state reduction per rank
        full_opt_bytes = sum(a.size * 8 for a in w0.values())
        self.assertEqual(zero1.optimizer_state_bytes_per_rank(4), full_opt_bytes // dp)

        # Single-device Adam reference
        w_ref = {k: v.copy() for k, v in w0.items()}
        m_ref = {k: np.zeros_like(v) for k, v in w0.items()}
        v_ref = {k: np.zeros_like(v) for k, v in w0.items()}

        for step in range(1, 6):
            per_rank_grads = [
                {k: rng.standard_normal(a.shape) * 0.05 for k, a in w0.items()}
                for _ in range(dp)
            ]
            w_z1 = zero1.step(per_rank_grads)
            bc1, bc2 = 1.0 - 0.9**step, 1.0 - 0.999**step
            for k in w0:
                g_mean = sum(g[k] for g in per_rank_grads) / dp
                m_ref[k] = 0.9 * m_ref[k] + 0.1 * g_mean
                v_ref[k] = 0.999 * v_ref[k] + 0.001 * (g_mean * g_mean)
                w_ref[k] -= 1e-2 * (m_ref[k] / bc1) / (np.sqrt(v_ref[k] / bc2) + 1e-8)
                np.testing.assert_allclose(w_z1[k], w_ref[k], rtol=1e-12, atol=1e-12)

    def test_1f1b_pipeline_matches_single_device_and_bounds_memory(self):
        rng = np.random.default_rng(789)
        dims = [8, 12, 12, 12, 6]  # 4 layers split across 4 stages
        ws = [rng.standard_normal((dims[i], dims[i + 1])) * 0.3 for i in range(4)]
        bs = [rng.standard_normal((1, dims[i + 1])) * 0.1 for i in range(4)]

        num_mb = 8
        mb_size = 2
        x_full = rng.standard_normal((num_mb * mb_size, dims[0]))
        y_full = rng.standard_normal((num_mb * mb_size, dims[-1]))

        def mse_loss_grad(pred, target):
            diff = pred - target
            loss = float(0.5 * np.mean(diff * diff))
            grad = diff / diff.size
            return loss, grad

        # Single-device full-batch reference
        ref_stage = PipelineStage(0, ws, bs, is_last=True)
        out_ref, cache_ref = ref_stage.forward_microbatch(x_full)
        loss_ref, dloss_ref = mse_loss_grad(out_ref, y_full)
        _, dw_ref, db_ref = ref_stage.backward_microbatch(dloss_ref, cache_ref)

        # 4-stage, 8-microbatch 1F1B pipeline
        stages = [
            PipelineStage(i, [ws[i]], [bs[i]], is_last=(i == 3)) for i in range(4)
        ]
        mbs = [
            (
                x_full[i * mb_size : (i + 1) * mb_size],
                y_full[i * mb_size : (i + 1) * mb_size],
            )
            for i in range(num_mb)
        ]
        res = run_1f1b_step(stages, mbs, mse_loss_grad)

        self.assertAlmostEqual(res["loss"], loss_ref, places=12)
        for i in range(4):
            np.testing.assert_allclose(res["dw"][i][0], dw_ref[i], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(res["db"][i][0], db_ref[i], rtol=1e-12, atol=1e-12)
        # 1F1B memory bound: peak in-flight activations <= (P - stage_id), strictly < M=8!
        self.assertEqual(res["peak_in_flight"], [4, 3, 2, 1])
        self.assertAlmostEqual(res["bubble_fraction"], 3 / 11, places=9)

    def test_alpa_planner_heterogeneous_and_hybrid_islands(self):
        model = TrainingModelSpec(
            name="125M-gpt",
            num_layers=12,
            hidden=768,
            ffn_hidden=3072,
            heads=12,
            vocab=32000,
            seq_len=512,
            global_batch=32,
            mixed_precision=True,
            optimizer="muon",
        )
        # Heterogeneous 2-stage island: 1 fast GPU + 1 slower GPU
        fast = DeviceMesh("rtx4090", num_devices=1, vram_bytes=24 * GIB, tflops=60.0)
        slow = DeviceMesh("rtx3060", num_devices=1, vram_bytes=12 * GIB, tflops=15.0)
        plan = plan_inter_op_dp(model, [fast, slow])
        self.assertIsNotNone(plan)
        # Fast GPU should be assigned strictly more layers than slow GPU!
        fast_layers = plan.stages[0].last_layer - plan.stages[0].first_layer
        slow_layers = plan.stages[1].last_layer - plan.stages[1].first_layer
        self.assertGreater(fast_layers, slow_layers)
        self.assertEqual(fast_layers + slow_layers, model.num_layers)
        self.assertLessEqual(plan.stages[1].intra.peak_vram_bytes, 12 * GIB)

        # Hybrid islands over WAN: eager DiLoCo must beat or match blocking
        island = [DeviceMesh("rtx3060-x2", num_devices=2, vram_bytes=12 * GIB, tflops=15.0)]
        hybrids = plan_hybrid_islands(
            model, island, num_islands=4, local_steps_h=32, wan_bw_mbps=100.0
        )
        by_name = {h.strategy: h for h in hybrids}
        self.assertIn("hybrid_diloco_eager", by_name)
        self.assertIn("hybrid_diloco_blocking", by_name)
        self.assertGreaterEqual(
            by_name["hybrid_diloco_eager"].tokens_per_sec,
            by_name["hybrid_diloco_blocking"].tokens_per_sec,
        )

    def test_tape_collective_primitives_and_autodiff(self):
        from ygaraty.compiler.plan import split
        from ygaraty.compiler.shapes import ShapeTape

        # 1. Megatron TP pattern on ShapeTape: copy_to_parallel_region -> matmul -> all_reduce
        tape = ShapeTape()
        x = tape.declare("x", (4, 8), dict(kind="zeros"))
        w1 = tape.declare("w1", (8, 4), dict(kind="zeros"), parameter=True)
        w2 = tape.declare("w2", (4, 8), dict(kind="zeros"), parameter=True)
        x_tp = tape.copy_to_parallel_region(x, group="tp", world_size=2)
        h = tape.relu(tape.matmul(x_tp, w1))
        y = tape.all_reduce(tape.matmul(h, w2), group="tp", world_size=2, op="sum")
        loss = tape.sum(y)
        tape.backward(loss)
        tasks = split(tape, tile_size=16)
        ops = [t.op for t in tasks]
        # Forward has copy_to_parallel_region + all_reduce; backward adds all_reduce for copy_to_parallel_region!
        self.assertEqual(ops.count("copy_to_parallel_region"), 1)
        self.assertEqual(ops.count("all_reduce"), 2)

        # 2. AllGather <-> ReduceScatter duals + P2P Send <-> Recv duals
        t2 = ShapeTape()
        a = t2.declare("a", (2, 8), dict(kind="zeros"), parameter=True)
        g = t2.all_gather(a, group="dp", world_size=2, axis=0)
        self.assertEqual(t2.shapes[g], (4, 8))
        rs = t2.reduce_scatter(g, group="dp", world_size=2, axis=0, op="mean")
        self.assertEqual(t2.shapes[rs], (2, 8))
        sent = t2.p2p_send(rs, peer=1, tag=7)
        t2.backward(t2.sum(sent))
        ops2 = [t.op for t in split(t2, tile_size=16)]
        self.assertEqual(ops2.count("all_gather"), 2)      # 1 fwd + 1 bwd of reduce_scatter
        self.assertEqual(ops2.count("reduce_scatter"), 2)  # 1 fwd + 1 bwd of all_gather
        self.assertEqual(ops2.count("p2p_send"), 1)
        self.assertEqual(ops2.count("p2p_recv"), 1)        # bwd of p2p_send

    def test_network_ring_all_reduce_over_tcp_ygt1(self):
        import socket
        import threading
        from ygaraty.training.collectives import NetworkCollectiveGroup

        # Allocate 3 ephemeral localhost TCP ports
        ports = []
        for _ in range(3):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            ports.append(s.getsockname()[1])
            s.close()
        peers = [("127.0.0.1", p) for p in ports]
        rng = np.random.default_rng(99)
        inputs = [rng.standard_normal((6, 10)) for _ in range(3)]
        expected = sum(inputs) / 3.0
        outputs: list[np.ndarray | None] = [None, None, None]
        errors: list[Exception] = []

        def worker(rank: int):
            grp = None
            try:
                grp = NetworkCollectiveGroup.create_ring(
                    rank, peers, bind_host="127.0.0.1", dtype="f64le", timeout=10.0
                )
                outputs[rank] = grp.all_reduce(inputs[rank], op="mean")
            except Exception as exc:
                errors.append(exc)
            finally:
                if grp:
                    grp.close()

        threads = [threading.Thread(target=worker, args=(r,)) for r in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(15.0)
        self.assertFalse(errors, f"Ring worker errors: {errors}")
        for r in range(3):
            np.testing.assert_allclose(outputs[r], expected, rtol=1e-12, atol=1e-12)

    def test_emit_training_plan_from_gguf_profile(self):
        from ygaraty.compiler.gguf_planner import LayerProfile, ModelProfile, WorkerProfile
        from ygaraty.compiler.training_planner import (
            ClusterTopology,
            emit_training_plan,
            mesh_from_worker_profile,
        )

        profile = ModelProfile(
            family="qwen-test",
            layers=tuple(LayerProfile(i, "dense", 0, 0, 0, 0) for i in range(12)),
            embed_bytes=0,
            head_bytes=0,
            ple_bytes=0,
            drafter_bytes=0,
            context=2048,
            vocab=32000,
            hidden=768,
            top_k=1,
            experts=1,
        )
        w0 = mesh_from_worker_profile(WorkerProfile(24 * GIB, 200.0, name="mac-m4"), tflops=15.0)
        w1 = mesh_from_worker_profile(WorkerProfile(16 * GIB, 100.0, name="amd-680m"), tflops=8.0)
        topo = ClusterTopology(
            island_meshes=(w0, w1), num_islands=2, local_steps_h=32, wan_bw_mbps=100.0
        )
        plan = emit_training_plan(profile, topo, seq_len=512, global_batch=32)
        self.assertEqual(plan["format"], "ygaraty-alpa-training-plan/v1")
        self.assertIn("intra_op_sharding", plan["inter_op_stages"][0])
        self.assertEqual(plan["outer_diloco_islands"]["num_islands"], 2)
        self.assertEqual(
            plan["inter_op_stages"][0]["layers"][0], 0
        )
        self.assertEqual(
            plan["inter_op_stages"][-1]["layers"][1], 12
        )


if __name__ == "__main__":
    unittest.main()
