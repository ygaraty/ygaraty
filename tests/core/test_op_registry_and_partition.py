"""Unit tests for #1 (op-registry lowering + real arena aliasing) and #4 (partition_tape)."""

from __future__ import annotations

from ygaraty.compiler.graph.shapes import ShapeTape
from ygaraty.compiler.planners import partition_tape
from ygaraty.compiler.planners.gguf_planner import (
    GIB,
    LayerProfile,
    ModelProfile,
    WorkerProfile,
    plan_execution_dag,
)
from ygaraty.compiler.planners.training_planner import (
    DeviceMesh,
    TrainingModelSpec,
    plan_inter_op_dp,
)
from ygaraty.compiler.stage_ir import validate_stage_image
from ygaraty.compiler.stage_ir.op_registry import list_registered_ops
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
from ygaraty.models.pascal_tape import build_pascal_tape
from ygaraty.training.transformer_graph import build_causal_transformer_tape


def test_custom_composable_tape_lowers_with_real_arena_aliasing() -> None:
    """Any brand-new ShapeTape composed from registered ops lowers with real arena aliasing."""
    assert {"embedding", "rms_norm", "gqa_attn", "swiglu", "residual_add", "sample"} <= set(
        list_registered_ops()
    )

    hidden, vocab, ctx = 128, 512, 1024
    tape = ShapeTape()
    cur = tape.op("input_tokens", [], (1, hidden), {}, name="in_tok")
    cur = tape.op("embedding", [cur], (1, hidden), {"hidden": hidden, "vocab": vocab}, name="emb")

    for layer in range(4):
        kv = tape.declare_state(f"kv_{layer}", (ctx, 64), dtype="f16")
        h = tape.op("rms_norm", [cur], (1, hidden), {"layer": layer}, name=f"l{layer}_ln1")
        attn = tape.op("gqa_attn", [h, kv], (1, hidden), {"layer": layer}, name=f"l{layer}_attn")
        cur = tape.op("residual_add", [cur, attn], (1, hidden), {"layer": layer}, name=f"l{layer}_res1")
        f_in = tape.op("rms_norm", [cur], (1, hidden), {"layer": layer}, name=f"l{layer}_ln2")
        ffn = tape.op("swiglu", [f_in], (1, hidden), {"layer": layer}, name=f"l{layer}_ffn")
        cur = tape.op("residual_add", [cur, ffn], (1, hidden), {"layer": layer}, name=f"l{layer}_res2")

    logits = tape.op("matmul", [cur], (1, vocab), {"role": "lm_head", "hidden": hidden}, name="head")
    logits = tape.op("logit_softcap", [logits], (1, vocab), {"cap": 20.0}, name="cap")
    tape.op("sample", [logits], (1, 1), {"vocab": vocab}, name="sample")

    manifest = {
        "paths": ["custom.gguf"],
        "config": {"layers": 4, "hidden": hidden, "vocab": vocab, "context": ctx},
        "tensors": {},
    }
    img = lower_tape_to_stage_ir(tape, manifest, first=0, last=4, context=ctx)
    validate_stage_image(img)

    # Real arena aliasing active: transient ops reuse a small set of arena_slot_* buffers
    assert img["arena"]["aliasedExecution"] is True
    assert img["arena"]["reuseRatio"] > 2.0
    assert len(img["arena"]["slotBuffers"]) == img["arena"]["slots"]
    slot_ids = set(img["arena"]["slotBuffers"])
    used_buf_ids = {
        entry
        for _, entries in img["bindings"]
        for entry in entries[0::3]
    }
    assert slot_ids & used_buf_ids, "Dispatches must bind directly to aliased arena slot buffers"


def test_partition_inference_tape_inserts_matched_p2p_and_lowers_each_stage() -> None:
    manifest = {
        "paths": ["model.safetensors"],
        "config": {
            "n_prelude": 2,
            "n_core": 4,
            "n_coda": 2,
            "n_passes": 2,
            "hidden": 128,
            "intermediate": 256,
            "kv_heads": 2,
            "head_dim": 32,
            "vocab": 512,
            "experts": 8,
            "top_k": 2,
            "context": 2048,
        },
        "tensors": {},
    }
    full_tape = build_pascal_tape(manifest, 0, 12, context=2048)
    pg = partition_tape(
        full_tape,
        [(0, 6), (6, 12)],
        worker_names=["AMD-680M", "Apple-M5"],
        backends=["vulkan", "metal"],
    )
    assert len(pg.stages) == 2
    s0, s1 = pg.stages

    # Boundary P2P sends on stage 0 match P2P recvs on stage 1
    assert len(s0.boundary_sends) >= 1
    assert len(s1.boundary_recvs) == len(s0.boundary_sends)
    assert {e["tag"] for e in s0.boundary_sends} == {e["tag"] for e in s1.boundary_recvs}

    # Persistent KV states are strictly partitioned across stages
    assert len(s0.tape.states) == 6
    assert len(s1.tape.states) == 6
    assert set(s0.tape.states).isdisjoint(set(s1.tape.states))

    # Every partitioned sub-tape lowers cleanly into a validated StageImageV2
    for st in pg.stages:
        ir = lower_tape_to_stage_ir(
            st.tape,
            manifest,
            first=st.layer_range[0],
            last=st.layer_range[1],
            context=2048,
        )
        validate_stage_image(ir)
        assert ir["arena"]["aliasedExecution"] is True


def test_partition_training_tape_from_alpa_plan_and_execution_dag() -> None:
    # 1. Partition a differentiable causal Transformer training ShapeTape via Alpa Level-2 DP
    train_tape, _, _ = build_causal_transformer_tape(
        vocab=64, hidden=32, ffn=64, heads=4, layers=4, seq_len=8, batch=2
    )
    t_spec = TrainingModelSpec(
        name="Train4L",
        num_layers=4,
        hidden=32,
        ffn_hidden=64,
        heads=4,
        vocab=64,
        seq_len=8,
        global_batch=8,
    )
    meshes = [
        DeviceMesh("M5", 1, 24 * GIB, 8.0),
        DeviceMesh("680M", 1, 16 * GIB, 3.0),
    ]
    alpa_plan = plan_inter_op_dp(t_spec, meshes, microbatch_candidates=(4,))
    assert alpa_plan is not None
    pg_train = partition_tape(train_tape, alpa_plan)
    assert len(pg_train.stages) == 2
    assert len(pg_train.stages[0].boundary_sends) >= 1
    assert len(pg_train.stages[1].boundary_recvs) == len(pg_train.stages[0].boundary_sends)
    # Disjoint per-stage parameters
    p0 = set(pg_train.stages[0].tape.parameters)
    p1 = set(pg_train.stages[1].tape.parameters)
    assert p0 and p1 and p0.isdisjoint(p1)

    # 2. Partition directly from an ExecutionDAG (including vision offload metadata)
    profile = ModelProfile(
        family="dense",
        layers=tuple(
            LayerProfile(
                index=i,
                kind="dense",
                trunk_bytes=50 * (1 << 20),
                moe_bytes=0,
                kv_per_slot_bytes=4 * (1 << 20),
                active_weight_bytes=50 * (1 << 20),
            )
            for i in range(4)
        ),
        embed_bytes=20 * (1 << 20),
        head_bytes=20 * (1 << 20),
        ple_bytes=0,
        drafter_bytes=0,
        context=1024,
        vocab=512,
        hidden=128,
        top_k=1,
        experts=1,
    )
    workers = [
        WorkerProfile(memory_budget_bytes=16 * GIB, bandwidth_gb_s=60.0, backend="vulkan", name="680M"),
        WorkerProfile(memory_budget_bytes=24 * GIB, bandwidth_gb_s=155.0, backend="metal", name="M5"),
    ]
    dag = plan_execution_dag(profile, workers, vision_bytes=500 * (1 << 20))
    pg_dag = partition_tape(train_tape, dag)
    assert len(pg_dag.stages) == 2
    assert pg_dag.to_dict()["dag"]["waves"] == [
        [n.node_id for n in wave] for wave in dag.parallel_waves()
    ]
