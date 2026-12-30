"""Tests for Phase 4: StageBoundary, generic ShapeTape block cost profiling, and 2-stage slicing."""

from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from ygaraty.compiler.graph.cost import (
    plan_blocks_to_stages,
    profile_shape_tape_blocks,
)
from ygaraty.compiler.graph.declarative import init_weights_from_tape
from ygaraty.compiler.graph.plan import split
from ygaraty.compiler.planners.partition import slice_shape_tape_stage
from ygaraty.runtime.local import execute_plan
from ygaraty.spec import (
    Activation,
    Input,
    Linear,
    MSE,
    ModelSpec,
    StageBoundary,
)
from ygaraty.training.native_cli import main_plan
from ygaraty.training.recipe_loader import load_recipe_file

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPES_DIR = REPO_ROOT / "recipes"


class GenericStagePartitioningTests(unittest.TestCase):
    def test_stage_boundary_roundtrips_and_profiles_blocks(self):
        model = ModelSpec(
            name="staged-mlp",
            inputs={"x": Input((4, 8)), "targets": Input((4, 2))},
            layers=[
                Linear(16, name="fc0"),
                Activation("relu"),
                StageBoundary("stage_0_end"),
                Linear(16, name="fc1"),
                Activation("relu"),
                StageBoundary("stage_1_end"),
                Linear(2, name="fc2"),
            ],
            loss=MSE(targets="targets"),
        )
        self.assertEqual(model, ModelSpec.from_dict(model.to_dict()))
        compiled = model.compile(backward=False)
        self.assertEqual(len(compiled.stage_boundaries), 2)
        self.assertEqual(compiled.stage_boundaries[0]["name"], "stage_0_end")

        blocks = profile_shape_tape_blocks(compiled)
        self.assertEqual([b.name for b in blocks], ["stage_0_end", "stage_1_end", "tail"])
        self.assertTrue(all(b.flops > 0 for b in blocks))
        self.assertTrue(all(b.parameter_bytes > 0 for b in blocks))

        plan = plan_blocks_to_stages(
            blocks,
            device_tflops=[2.0, 1.0],
            device_vram_bytes=[1 << 30, 1 << 30],
            inter_stage_bw_gb_s=1.0,
            num_microbatches=4,
        )
        self.assertEqual(plan["num_stages"], 2)
        self.assertEqual(sum(plan["stage_block_splits"]), 3)

    def test_train_plan_cli_plans_non_transformer_convnet_recipe(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main_plan(
                [
                    "--recipe",
                    str(RECIPES_DIR / "convnet_fashion_mnist.json"),
                    "--devices-per-island",
                    "2",
                    "--stage-capacities",
                    "3.0,1.0",
                ]
            )
        self.assertEqual(rc, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["model"], "fashion-mnist-convnet")
        self.assertEqual(plan["strategy"], "generic_shape_tape_1f1b")
        self.assertEqual(plan["num_stages"], 2)
        self.assertEqual(sum(plan["stage_block_splits"]), plan["num_blocks"])

    def test_bundled_causal_lm_100m_profiles_from_repeat_boundaries(self):
        if not RECIPES_DIR.is_dir():
            self.skipTest("Bundled recipes/ directory not present in isolated wheel")

        compiled = load_recipe_file(
            RECIPES_DIR / "causal_lm_100m.json"
        ).to_shape_tape(backward=False)
        blocks = profile_shape_tape_blocks(compiled)
        # 12 Repeat boundaries + tail (ln_f + lm_head + loss)
        self.assertEqual(len(blocks), 13)
        plan = plan_blocks_to_stages(
            blocks,
            device_tflops=[2.0, 1.0, 1.0],
            device_vram_bytes=[16 << 30, 16 << 30, 16 << 30],
            num_microbatches=4,
        )
        self.assertEqual(plan["num_stages"], 3)
        self.assertEqual(sum(plan["stage_block_splits"]), 13)
        # Faster GPU-0 should receive at least as many blocks as slower GPUs
        self.assertGreaterEqual(plan["stage_block_splits"][0], plan["stage_block_splits"][2])

    def test_two_stage_sliced_forward_and_backward_matches_single_stage(self):
        model = ModelSpec(
            name="two-stage-parity",
            inputs={"x": Input((4, 6)), "targets": Input((4, 2))},
            layers=[
                Linear(8, name="fc0"),
                Activation("relu"),
                StageBoundary("mid"),
                Linear(2, name="fc1"),
            ],
            loss=MSE(targets="targets"),
        )
        # Single-stage reference
        full_fwd = model.compile(backward=False)
        blocks = profile_shape_tape_blocks(full_fwd)
        self.assertEqual(len(blocks), 2)

        full_bwd = model.compile(backward=True)
        weights = init_weights_from_tape(full_bwd, seed=77, dtype=np.float64)
        rng = np.random.default_rng(13)
        x_val = rng.normal(size=(4, 6))
        t_val = rng.normal(size=(4, 2))

        ref_env = {**weights, "x": x_val, "targets": t_val}
        for name, meta in full_bwd.tape.values.items():
            if name not in ref_env and meta.get("kind") == "constant":
                ref_env[name] = np.asarray(meta["data"], dtype=np.float64)
        ref_tasks = split(full_bwd.tape, tile_size=32)
        ref_targets = [full_bwd.loss, *[full_bwd.tape.gradients[p] for p in full_bwd.parameters]]
        ref_out = execute_plan(ref_tasks, ref_env, ref_targets)

        # Two-stage sliced execution
        s0_tape, s0_in, s0_out = slice_shape_tape_stage(
            full_fwd, blocks[0].node_start, blocks[0].node_end, stage_id=0, num_stages=2
        )
        s1_tape, s1_in, s1_out = slice_shape_tape_stage(
            full_fwd, blocks[1].node_start, blocks[1].node_end, stage_id=1, num_stages=2
        )
        self.assertEqual(s0_in, [])
        self.assertEqual(s0_out, s1_in)
        boundary_tid = s0_out[0]

        # Stage 0 forward -> boundary activation
        s0_fwd_tasks = split(s0_tape, tile_size=32)
        s0_env = {p: weights[p] for p in s0_tape.parameters}
        s0_env["x"] = x_val
        act_val = execute_plan(s0_fwd_tasks, s0_env, [boundary_tid])[boundary_tid]

        # Stage 1 forward + backward -> loss, stage-1 param grads, and d_boundary
        s1_loss = s1_out[0]
        s1_tape.backward(s1_loss, input_gradients=True)
        s1_env = {p: weights[p] for p in s1_tape.parameters}
        s1_env[boundary_tid] = act_val
        s1_env["targets"] = t_val
        for name, meta in s1_tape.values.items():
            if name not in s1_env and meta.get("kind") == "constant":
                s1_env[name] = np.asarray(meta["data"], dtype=np.float64)
        s1_tasks = split(s1_tape, tile_size=32)
        s1_grads = [s1_tape.gradients[p] for p in s1_tape.parameters]
        d_boundary_tid = s1_tape.all_gradients[boundary_tid]
        s1_res = execute_plan(
            s1_tasks, s1_env, [s1_loss, d_boundary_tid, *s1_grads]
        )

        # Verify loss & stage-1 gradients match single-stage reference
        np.testing.assert_allclose(s1_res[s1_loss], ref_out[full_bwd.loss], rtol=1e-10, atol=1e-12)
        for p in s1_tape.parameters:
            np.testing.assert_allclose(
                s1_res[s1_tape.gradients[p]],
                ref_out[full_bwd.tape.gradients[p]],
                rtol=1e-10,
                atol=1e-12,
            )

        # Stage 0 backward seeded by upstream gradient from stage 1 (via surrogate sum(act * d_act))
        d_act = s1_res[d_boundary_tid]
        d_act_id = s0_tape.declare("d_act_upstream", d_act.shape, dict(kind="zeros"))
        surrogate = s0_tape.sum(s0_tape.mul(boundary_tid, d_act_id))
        s0_tape.backward(surrogate, input_gradients=False)
        s0_bwd_env = {**s0_env, d_act_id: d_act}
        for name, meta in s0_tape.values.items():
            if name not in s0_bwd_env and meta.get("kind") == "constant":
                s0_bwd_env[name] = np.asarray(meta["data"], dtype=np.float64)
        s0_bwd_tasks = split(s0_tape, tile_size=32)
        s0_res = execute_plan(
            s0_bwd_tasks, s0_bwd_env, [s0_tape.gradients[p] for p in s0_tape.parameters]
        )
        for p in s0_tape.parameters:
            np.testing.assert_allclose(
                s0_res[s0_tape.gradients[p]],
                ref_out[full_bwd.tape.gradients[p]],
                rtol=1e-10,
                atol=1e-12,
            )

    def test_slice_with_p2p_inserts_matched_send_and_recv(self):
        model = ModelSpec(
            name="p2p-stages",
            inputs={"x": Input((2, 4))},
            layers=[Linear(4), StageBoundary("cut"), Linear(2)],
        )
        compiled = model.compile(backward=False)
        blocks = profile_shape_tape_blocks(compiled)
        s0, _, _ = slice_shape_tape_stage(
            compiled, blocks[0].node_start, blocks[0].node_end, stage_id=0, num_stages=2, insert_p2p=True
        )
        s1, _, _ = slice_shape_tape_stage(
            compiled, blocks[1].node_start, blocks[1].node_end, stage_id=1, num_stages=2, insert_p2p=True
        )
        self.assertTrue(any(n.op == "p2p_send" and n.attrs["peer"] == 1 for n in s0.nodes))
        self.assertTrue(any(n.op == "p2p_recv" and n.attrs["peer"] == 0 for n in s1.nodes))
