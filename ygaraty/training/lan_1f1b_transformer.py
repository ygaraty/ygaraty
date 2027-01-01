"""Multi-stage 1F1B Pipeline Causal Transformer on native Metal & Vulkan GPUs.

Splits Transformer layers across S heterogeneous hosts (e.g. Apple M5 Metal ->
AMD Radeon 680M Vulkan -> Apple M1 Metal) connected by persistent TCP YGT1
P2PChannels, executing schedule_1f1b with activation checkpointing (only h_in
kept per in-flight microbatch, bounded by S <= num_microbatches).
"""

from __future__ import annotations

import json
import math
import os
import socket
import struct
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ygaraty.backends.native.training.executor import (
    MetalTrainingExecutor,
    open_training_executor,
)
from ygaraty.compiler.tasks import Input, Task
from ygaraty.training.collectives import P2PChannel, schedule_1f1b
from ygaraty.training.transformer import StepPlan


@dataclass(frozen=True)
class PipelineModelSpec:
    name: str
    layers: int
    hidden: int
    ffn: int
    heads: int
    vocab: int
    micro_batch: int
    seq_len: int
    num_microbatches: int
    lr: float = 4e-4


PIPELINE_SPECS: dict[str, PipelineModelSpec] = {
    "mini": PipelineModelSpec("Mini-Pipe", 6, 64, 128, 2, 128, 2, 16, 4, lr=3e-3),
    "30m": PipelineModelSpec("30M-Pipe", 6, 512, 2048, 8, 8192, 6, 128, 4, lr=4e-4),
    "100m": PipelineModelSpec("97.6M-Pipe", 12, 768, 3072, 12, 8192, 6, 128, 4, lr=3e-4),
    "gpt2_1024": PipelineModelSpec("GPT2-T1024", 12, 768, 3072, 12, 8192, 1, 1024, 3, lr=3e-4),
    "160m": PipelineModelSpec("160M-Pipe", 21, 768, 3072, 12, 8192, 4, 128, 6, lr=2e-4),
    "300m": PipelineModelSpec("319M-Pipe", 24, 1024, 4096, 16, 8192, 2, 128, 6, lr=1.5e-4),
}


def init_full_transformer_weights(
    spec: PipelineModelSpec, *, seed: int = 2026
) -> dict[str, np.ndarray]:
    """Deterministic full-model weights (identical across single-GPU and S-stage PP)."""
    rng = np.random.default_rng(seed)
    D, FFN, V = spec.hidden, spec.ffn, spec.vocab
    s = 1.0 / math.sqrt(D)
    weights = {
        "tok_emb": rng.normal(0, s, (V, D)).astype(np.float32),
        "ln_f_g": np.ones((1, D), dtype=np.float32),
        "ln_f_b": np.zeros((1, D), dtype=np.float32),
        "lm_head": rng.normal(0, s, (D, V)).astype(np.float32),
    }
    for l in range(spec.layers):
        weights[f"l{l}.ln1_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"l{l}.ln1_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"l{l}.wqkv"] = rng.normal(0, s, (D, 3 * D)).astype(np.float32)
        weights[f"l{l}.wo"] = rng.normal(0, s / math.sqrt(2 * spec.layers), (D, D)).astype(np.float32)
        weights[f"l{l}.ln2_g"] = np.ones((1, D), dtype=np.float32)
        weights[f"l{l}.ln2_b"] = np.zeros((1, D), dtype=np.float32)
        weights[f"l{l}.w1"] = rng.normal(0, s, (D, FFN)).astype(np.float32)
        weights[f"l{l}.w2"] = rng.normal(0, 1.0 / math.sqrt(FFN), (FFN, D)).astype(np.float32)
    return weights


def plan_pipeline_stages(
    spec: PipelineModelSpec,
    meshes,
    *,
    inter_link_gb_s: float = 1.0,
) -> list[tuple[int, int]]:
    """Use `compiler.planners.training_planner.plan_inter_op_dp` to partition layers."""
    from ygaraty.compiler.planners.training_planner import (
        TrainingModelSpec,
        plan_inter_op_dp,
    )

    t_spec = TrainingModelSpec(
        name="PipelineCausalTransformer",
        num_layers=spec.layers,
        hidden=spec.hidden,
        ffn_hidden=spec.ffn,
        heads=spec.heads,
        vocab=spec.vocab,
        seq_len=spec.seq_len,
        global_batch=spec.micro_batch * spec.num_microbatches,
        mixed_precision=True,
        optimizer="adam",
    )
    island_plan = plan_inter_op_dp(
        t_spec,
        list(meshes),
        inter_stage_bw_gb_s=inter_link_gb_s,
        microbatch_candidates=(spec.num_microbatches,),
    )
    if island_plan is not None and island_plan.stages:
        return [(s.first_layer, s.last_layer) for s in island_plan.stages]
    return partition_layers(spec.layers, len(meshes))


def partition_layers(
    total_layers: int,
    num_stages: int,
    *,
    stage_counts: list[int] | None = None,
    stage_capacities: list[float] | None = None,
    stage_plans=None,
) -> list[tuple[int, int]]:
    """Partition layers from an Alpa `PipelineStagePlan`, explicit counts, or capacities."""
    if stage_plans is not None:
        return [(int(s.first_layer), int(s.last_layer)) for s in stage_plans]
    if stage_counts is not None:
        if len(stage_counts) != num_stages or sum(stage_counts) != total_layers or any(c < 1 for c in stage_counts):
            raise ValueError(f"Invalid layer split {stage_counts} for {total_layers} layers / {num_stages} stages")
        counts = list(stage_counts)
    elif stage_capacities is not None:
        if len(stage_capacities) != num_stages or any(c <= 0 for c in stage_capacities):
            raise ValueError("Invalid stage_capacities")
        total_cap = sum(stage_capacities)
        raw = [max(1.0, total_layers * (c / total_cap)) for c in stage_capacities]
        counts = [max(1, int(round(x))) for x in raw]
        while sum(counts) > total_layers:
            idx = max(range(num_stages), key=lambda i: counts[i] - raw[i] if counts[i] > 1 else -1e9)
            counts[idx] -= 1
        while sum(counts) < total_layers:
            idx = max(range(num_stages), key=lambda i: raw[i] - counts[i])
            counts[idx] += 1
    else:
        base, rem = divmod(total_layers, num_stages)
        counts = [base + (1 if s < rem else 0) for s in range(num_stages)]
    out = []
    cur = 0
    for n in counts:
        out.append((cur, cur + n))
        cur += n
    return out


def stage_weight_slice(
    full_weights: dict[str, np.ndarray],
    stage_id: int,
    num_stages: int,
    layer_range: tuple[int, int],
) -> dict[str, np.ndarray]:
    l0, l1 = layer_range
    w: dict[str, np.ndarray] = {}
    if stage_id == 0:
        w["tok_emb"] = full_weights["tok_emb"].copy()
    for l in range(l0, l1):
        for suffix in ("ln1_g", "ln1_b", "wqkv", "wo", "ln2_g", "ln2_b", "w1", "w2"):
            k = f"l{l}.{suffix}"
            w[k] = full_weights[k].copy()
    if stage_id == num_stages - 1:
        for k in ("ln_f_g", "ln_f_b", "lm_head"):
            w[k] = full_weights[k].copy()
    return w


def build_stage_plan(
    spec: PipelineModelSpec,
    stage_id: int,
    num_stages: int,
    layer_range: tuple[int, int],
    stage_weights: dict[str, np.ndarray],
) -> tuple[StepPlan, dict[str, dict[str, np.ndarray]], set[str], str, str | None]:
    """Build a compile-once forward + recompute-backward + grad-accum StepPlan for one stage."""
    l0, l1 = layer_range
    BT = spec.micro_batch * spec.seq_len
    D, FFN, V = spec.hidden, spec.ffn, spec.vocab
    is_first = stage_id == 0
    is_last = stage_id == num_stages - 1

    parameters = {n: n.replace(".", "_") for n in stage_weights}
    # Use state_parameters["m"] as on-GPU gradient accumulators across M microbatches
    state_parameters = {
        "m": {n: f"gacc_{p}" for n, p in parameters.items()},
        "v": {},
    }
    constants: dict[str, np.ndarray] = {}
    tasks: list[Task] = []

    if is_first:
        tasks.append(Task(f"h_{l0}", "embedding", [Input("tok_emb")], (BT, D), {"ids": [0] * BT}))
        cur = f"h_{l0}"
    else:
        constants["h_in"] = np.zeros((BT, D), dtype=np.float32)
        cur = "h_in"

    from ygaraty.training.transformer_graph import (
        emit_causal_block_bwd,
        emit_causal_block_fwd,
    )

    for l in range(l0, l1):
        cur = emit_causal_block_fwd(
            tasks,
            l,
            cur,
            bt=BT,
            seq_len=spec.seq_len,
            hidden=D,
            ffn=FFN,
            heads=spec.heads,
        )

    grads: dict[str, str] = {}
    if is_last:
        tasks.append(Task("ln_f", "layer_norm", [Input(cur), Input("ln_f_g"), Input("ln_f_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task("logits", "matmul", [Input("ln_f"), Input("lm_head")], (BT, V)))
        tasks.append(Task("loss", "cross_entropy", [Input("logits")], (1, 1), {"targets": [0] * BT, "label_smoothing": 0.0, "count": BT}))
        fwd_out_id = "loss"
        loss_id = "loss"
        constants["loss_seed"] = np.full((1, 1), 1.0 / spec.num_microbatches, dtype=np.float32)

        tasks.append(Task("d_logits", "ce_backward", [Input("logits"), Input("loss_seed")], (BT, V), {"targets": [0] * BT, "label_smoothing": 0.0, "count": BT}))
        tasks.append(Task("ln_f_t", "transpose", [Input("ln_f")], (D, BT)))
        tasks.append(Task("g_lm_head", "matmul", [Input("ln_f_t"), Input("d_logits")], (D, V)))
        grads["lm_head"] = "g_lm_head"
        tasks.append(Task("lm_head_t", "transpose", [Input("lm_head")], (V, D)))
        tasks.append(Task("d_ln_f", "matmul", [Input("d_logits"), Input("lm_head_t")], (BT, D)))
        tasks.append(Task(f"d_h_{l1}", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task("g_ln_f_g", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task("g_ln_f_b", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads["ln_f_g"], grads["ln_f_b"] = "g_ln_f_g", "g_ln_f_b"
        d_cur = f"d_h_{l1}"
    else:
        fwd_out_id = cur
        tasks.append(Task("stage_z", "sum", [Input(cur)], (1, 1)))
        loss_id = "stage_z"
        constants["dh_out"] = np.zeros((BT, D), dtype=np.float32)
        d_cur = "dh_out"

    for l in range(l1 - 1, l0 - 1, -1):
        h_prev = "h_in" if (not is_first and l == l0) else f"h_{l}"
        d_cur = emit_causal_block_bwd(
            tasks,
            grads,
            l,
            h_prev,
            d_cur,
            bt=BT,
            seq_len=spec.seq_len,
            hidden=D,
            ffn=FFN,
            heads=spec.heads,
        )

    dh_in_id: str | None = None
    if is_first:
        tasks.append(Task("g_tok_emb", "embedding_backward", [Input(d_cur)], (V, D), {"ids": [0] * BT}))
        grads["tok_emb"] = "g_tok_emb"
    else:
        dh_in_id = d_cur

    updates: dict[str, str] = {}
    for name, pid in parameters.items():
        sh = stage_weights[name].shape
        gid = grads[pid]
        acc_id = state_parameters["m"][name]
        tasks.append(Task(f"acc_{pid}", "add", [Input(acc_id), Input(gid)], sh))
        updates[acc_id] = f"acc_{pid}"

    plan = StepPlan(tasks, constants, parameters, updates, loss_id, 1, state_parameters)
    grad_acc = {"m": {n: np.zeros_like(a) for n, a in stage_weights.items()}, "v": {}}
    keep_ids = {fwd_out_id}
    if dh_in_id is not None:
        keep_ids.add(dh_in_id)
    return plan, grad_acc, keep_ids, fwd_out_id, dh_in_id


def run_pipeline_stage(
    *,
    spec: PipelineModelSpec,
    stage_id: int,
    num_stages: int,
    steps: int,
    tokens: np.ndarray,
    prev_chan: P2PChannel | None,
    next_chan: P2PChannel | None,
    seed: int = 2026,
    mixed_precision: bool = True,
    layer_split: list[int] | None = None,
    wire_dtype: str = "f32le",
) -> dict:
    """Execute one stage of an S-stage 1F1B Pipeline Causal Transformer on Metal/Vulkan."""
    full_weights = init_full_transformer_weights(spec, seed=seed)
    layer_range = partition_layers(spec.layers, num_stages, stage_counts=layer_split)[stage_id]
    weights = stage_weight_slice(full_weights, stage_id, num_stages, layer_range)
    del full_weights
    param_count = sum(a.size for a in weights.values())

    plan, grad_acc, keep_ids, fwd_out_id, dh_in_id = build_stage_plan(
        spec, stage_id, num_stages, layer_range, weights
    )
    is_first = stage_id == 0
    is_last = stage_id == num_stages - 1

    # Host Adam state for this stage's shard (updated once per global step after M microbatches)
    adam_m = {k: np.zeros_like(v, dtype=np.float32) for k, v in weights.items()}
    adam_v = {k: np.zeros_like(v, dtype=np.float32) for k, v in weights.items()}
    b1, b2, eps = 0.9, 0.98, 1e-8

    # Deterministic microbatch stream (Stage 0 reads input_ids, last stage reads target_ids)
    rng = np.random.default_rng(seed + 77)
    max_start = len(tokens) - spec.seq_len - 1
    offsets = np.arange(spec.seq_len, dtype=np.int64)
    batches: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for _ in range(steps):
        step_mbs = []
        for _ in range(spec.num_microbatches):
            starts = rng.integers(0, max_start, size=spec.micro_batch)
            idx = starts[:, None] + offsets[None, :]
            step_mbs.append((tokens[idx].ravel(), tokens[idx + 1].ravel()))
        batches.append(step_mbs)

    schedule = schedule_1f1b(num_stages, spec.num_microbatches)[stage_id]

    ex = MetalTrainingExecutor(mixed_precision=mixed_precision)
    try:
        compiled = ex.compile_step_schedule(
            plan, weights, grad_acc, keep_ids=keep_ids, copy_weights_back=False
        )
        fwd_ops = compiled["op_marks"][fwd_out_id]
        total_ops = compiled["num_ops"]

        step_losses: list[float] = []
        total_gpu_s = 0.0
        total_comm_s = 0.0
        peak_inflight = 0
        t0 = time.perf_counter()

        for step_idx in range(1, steps + 1):
            ex.load_compiled_weights(compiled, weights, reset_moments=True)
            inflight: dict[int, np.ndarray] = {}
            mb_losses: list[float] = []

            for act in schedule:
                kind, mb = act.kind, act.microbatch
                if kind == "F":
                    if is_first:
                        inp_ids, tgt_ids = batches[step_idx - 1][mb]
                        ex.set_compiled_tokens(compiled, inp_ids, tgt_ids)
                        inflight[mb] = inp_ids
                    else:
                        tc0 = time.perf_counter()
                        h_in = prev_chan.recv()
                        total_comm_s += time.perf_counter() - tc0
                        ex.set_compiled_constant(compiled, "h_in", h_in)
                        inflight[mb] = h_in
                    peak_inflight = max(peak_inflight, len(inflight))

                    if is_last:
                        if not is_first:
                            inp_ids, tgt_ids = batches[step_idx - 1][mb]
                            ex.set_compiled_tokens(compiled, inp_ids, tgt_ids)
                        total_gpu_s += ex.run_compiled_prefix(compiled, fwd_ops)
                        mb_losses.append(float(compiled["arena_np"][compiled["loss_offset"]]))
                    else:
                        total_gpu_s += ex.run_compiled_prefix(compiled, fwd_ops)
                        h_out = ex.read_compiled_view(compiled, fwd_out_id)
                        tc0 = time.perf_counter()
                        next_chan.send(h_out, dtype=wire_dtype)
                        total_comm_s += time.perf_counter() - tc0
                else:
                    saved = inflight.pop(mb)
                    if is_first:
                        _, tgt_ids = batches[step_idx - 1][mb]
                        ex.set_compiled_tokens(compiled, saved, tgt_ids)
                    else:
                        ex.set_compiled_constant(compiled, "h_in", saved)

                    if is_last:
                        if not is_first:
                            inp_ids, tgt_ids = batches[step_idx - 1][mb]
                            ex.set_compiled_tokens(compiled, inp_ids, tgt_ids)
                    else:
                        tc0 = time.perf_counter()
                        dh_out = next_chan.recv()
                        total_comm_s += time.perf_counter() - tc0
                        ex.set_compiled_constant(compiled, "dh_out", dh_out)

                    total_gpu_s += ex.run_compiled_prefix(compiled, total_ops)
                    if not is_first:
                        dh_in = ex.read_compiled_view(compiled, dh_in_id)
                        tc0 = time.perf_counter()
                        prev_chan.send(dh_in, dtype=wire_dtype)
                        total_comm_s += time.perf_counter() - tc0

            # Adam update on accumulated microbatch gradients
            grads = ex.read_compiled_moments(compiled, "m")
            bc1 = 1.0 - b1**step_idx
            bc2 = 1.0 - b2**step_idx
            for k, g in grads.items():
                adam_m[k] = b1 * adam_m[k] + (1.0 - b1) * g
                adam_v[k] = b2 * adam_v[k] + (1.0 - b2) * (g * g)
                m_hat = adam_m[k] / bc1
                v_hat = adam_v[k] / bc2
                weights[k] = (weights[k] - spec.lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

            if is_last:
                step_losses.append(float(np.mean(mb_losses)))

        wall_s = time.perf_counter() - t0
        total_tokens = steps * spec.num_microbatches * spec.micro_batch * spec.seq_len
        return dict(
            spec=spec.name,
            stage=stage_id,
            num_stages=num_stages,
            layers=list(layer_range),
            device=ex.device_name,
            backend=ex.backend,
            stage_params_m=round(param_count / 1e6, 2),
            arena_mb=round(compiled["arena_bytes"] / (1024 * 1024), 1),
            peak_inflight_microbatches=peak_inflight,
            steps=steps,
            total_tokens=total_tokens,
            wall_s=round(wall_s, 3),
            gpu_s=round(total_gpu_s, 3),
            comm_s=round(total_comm_s, 3),
            tokens_per_sec=round(total_tokens / max(1e-6, wall_s), 1),
            losses=[round(x, 4) for x in step_losses],
            bytes_sent_mb=round(
                ((next_chan.bytes_sent if next_chan else 0) + (prev_chan.bytes_sent if prev_chan else 0))
                / (1024 * 1024),
                2,
            ),
            bytes_recv_mb=round(
                ((next_chan.bytes_recv if next_chan else 0) + (prev_chan.bytes_recv if prev_chan else 0))
                / (1024 * 1024),
                2,
            ),
        )
    finally:
        ex.close()


# ---------------------------------------------------------------------------
# Generic ShapeTape-driven 1F1B Pipeline (any recipe, on-GPU optimizer,
# tied-parameter sync, true global grad clipping, async P2P, checkpoints)
# ---------------------------------------------------------------------------


def save_pipeline_checkpoint(
    path: Path,
    weights: Mapping[str, np.ndarray],
    moments: Mapping[str, Mapping[str, np.ndarray]],
    *,
    step: int,
    stage_id: int,
    num_stages: int,
    val_loss: float | None = None,
) -> Path:
    """Atomically save one pipeline stage's weights, optimizer moments, and step metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        f"w/{k}": np.asarray(v, dtype=np.float32) for k, v in weights.items()
    }
    for kind in ("m", "v"):
        for k, v in moments.get(kind, {}).items():
            payload[f"{kind}/{k}"] = np.asarray(v, dtype=np.float32)
    meta = {
        "step": int(step),
        "stage_id": int(stage_id),
        "num_stages": int(num_stages),
        "val_loss": float(val_loss) if val_loss is not None else None,
    }
    payload["__meta__"] = np.frombuffer(
        json.dumps(meta).encode("utf-8"), dtype=np.uint8
    )
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    np.savez(tmp, **payload)
    os.replace(tmp, path)
    return path


def load_pipeline_checkpoint(
    path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Load one pipeline stage's weights, optimizer moments, and step metadata."""
    path = Path(path)
    weights: dict[str, np.ndarray] = {}
    moments: dict[str, dict[str, np.ndarray]] = {"m": {}, "v": {}}
    meta: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            if key == "__meta__":
                meta = json.loads(bytes(data[key].tolist()).decode("utf-8"))
            elif key.startswith("w/"):
                weights[key[2:]] = np.asarray(data[key], dtype=np.float32).copy()
            elif key.startswith("m/"):
                moments["m"][key[2:]] = np.asarray(data[key], dtype=np.float32).copy()
            elif key.startswith("v/"):
                moments["v"][key[2:]] = np.asarray(data[key], dtype=np.float32).copy()
    return weights, moments, meta


def _compute_pipeline_lr(opt_spec: Mapping[str, Any], step: int) -> float:
    from ygaraty.training.lan_diloco_transformer import cosine_lr, inv_sqrt_lr

    base_lr = float(opt_spec.get("lr", opt_spec.get("learning_rate", 1e-3)))
    warmup = int(opt_spec.get("warmup_steps", 0))
    schedule = str(opt_spec.get("lr_schedule", "constant")).strip().lower()
    if schedule == "cosine":
        total_steps = int(opt_spec.get("total_steps", 0))
        min_ratio = float(opt_spec.get("min_lr_ratio", 0.1))
        return cosine_lr(step, base_lr, warmup, total_steps, min_ratio)
    if schedule == "inv_sqrt":
        return inv_sqrt_lr(step, base_lr, warmup)
    if warmup > 0 and step <= warmup:
        return base_lr * (max(1, step) / warmup)
    return base_lr


def build_recipe_pipeline_stage(
    compiled,
    stage_id: int,
    num_stages: int,
    *,
    num_microbatches: int = 4,
    seed: int = 2026,
    layer_split: Sequence[int] | None = None,
    stage_capacities: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compile any forward ``CompiledDeclarativeTape`` into a single-arena 3-phase 1F1B stage.

    Phases inside the single compiled ``StepPlan``:
      1. Forward pass (``0 .. fwd_end``)
      2. Recompute-backward + on-GPU gradient accumulation (``0 .. bwd_end``)
      3. Optional local L2 gradient norm (``bwd_end .. gnorm_end``)
      4. On-GPU optimizer update (AdamW / Muon / SGD) + zero accumulators (``opt_start .. num_ops``)
    """
    from ygaraty.compiler.graph.declarative import init_weights_from_tape
    from ygaraty.compiler.graph.optimizer import append_whole_tensor_optimizer
    from ygaraty.compiler.planners.partition import (
        partition_compiled_tape_for_pipeline,
    )

    if num_microbatches < 1:
        raise ValueError("num_microbatches must be >= 1")
    part = partition_compiled_tape_for_pipeline(
        compiled,
        num_stages,
        layer_split=layer_split,
        stage_capacities=stage_capacities,
    )
    st = part["stages"][stage_id]
    stage_tape = st["tape"]
    b_inputs: list[str] = list(st["boundary_inputs"])
    b_outputs: list[str] = list(st["boundary_outputs"])
    stage_params: tuple[str, ...] = tuple(st["parameters"])
    unique_params: tuple[str, ...] = tuple(st["unique_parameters"])
    tied_params: dict[str, tuple[int, ...]] = dict(st["tied_parameters"])
    is_last = stage_id == num_stages - 1

    # Deterministic full-model init -> slice to this stage so multi-stage matches single-GPU.
    full_weights = init_weights_from_tape(compiled, seed=seed, dtype=np.float32)
    weights = {p: full_weights[p].copy() for p in stage_params}
    del full_weights

    forward_node_count = len(stage_tape.nodes)
    if forward_node_count == 0:
        raise ValueError(f"Pipeline stage {stage_id} has zero forward nodes")
    fwd_last_id = stage_tape.nodes[-1].id

    # Seed reverse-mode autodiff on this stage's sub-tape.
    dh_out_const_names: dict[str, str] = {}
    if is_last:
        if compiled.loss is None:
            raise ValueError(f"Recipe {compiled.name!r} has no loss")
        stage_tape.backward(compiled.loss)
        loss_id = compiled.loss
    else:
        seed_grads: dict[str, str] = {}
        for out_id in b_outputs:
            gname = f"__dh_out_{out_id}"
            g_id = stage_tape.declare(
                gname, stage_tape.shapes[out_id], dict(kind="zeros"), parameter=False
            )
            dh_out_const_names[out_id] = g_id
            seed_grads[out_id] = g_id
        stage_tape.backward(loss=None, seed_gradients=seed_grads)
        loss_id = "__stage_loss__"

    # Map every boundary input to its backward gradient tensor ID (to send upstream).
    dh_in_ids: dict[str, str] = {}
    for inp_id in b_inputs:
        gid = stage_tape.all_gradients.get(inp_id)
        if gid is None:
            gid = stage_tape.declare(
                f"__zero_dh_in_{inp_id}",
                stage_tape.shapes[inp_id],
                dict(kind="zeros"),
                parameter=False,
            )
        dh_in_ids[inp_id] = gid

    tasks: list[Task] = [
        Task(
            node.id,
            node.op,
            [Input(inp) for inp in node.inputs],
            tuple(node.shape),
            dict(node.attrs),
        )
        for node in stage_tape.nodes
    ]

    param_set = set(stage_params)
    constants: dict[str, np.ndarray] = {}
    for name, meta in stage_tape.values.items():
        if name in param_set:
            continue
        if isinstance(meta, Mapping) and meta.get("kind") == "constant":
            constants[name] = np.asarray(meta["data"], dtype=np.float32)
        elif isinstance(meta, Mapping) and "shape" in meta:
            constants[name] = np.zeros(tuple(meta["shape"]), dtype=np.float32)
    if not is_last:
        constants[loss_id] = np.zeros((1, 1), dtype=np.float32)

    # Phase 2 tail: on-GPU gradient accumulation into pinned acc_<p> constants.
    acc_const_names: dict[str, str] = {}
    acc_copy_pairs: list[tuple[str, str]] = []
    bwd_last_id = tasks[-1].id
    for p in stage_params:
        sh = weights[p].shape
        acc_name = f"__acc_{p}"
        acc_const_names[p] = acc_name
        constants[acc_name] = np.zeros(sh, dtype=np.float32)
        gid = stage_tape.gradients[p]
        nxt_id = f"__acc_next_{p}"
        tasks.append(Task(nxt_id, "add", [Input(acc_name), Input(gid)], sh))
        acc_copy_pairs.append((nxt_id, acc_name))
        bwd_last_id = nxt_id

    phase_markers: dict[str, str] = {
        "fwd_end": fwd_last_id,
        "bwd_end": bwd_last_id,
    }
    phase_copy_backs: dict[str, list[tuple[str, str]]] = (
        {bwd_last_id: acc_copy_pairs} if acc_copy_pairs else {}
    )

    opt = compiled.optimizer_spec or {}
    opt_kind = str(opt.get("kind", opt.get("optimizer", "adam"))).strip().lower()
    if opt_kind == "adamw":
        opt_kind = "adam"
    lr = float(opt.get("lr", opt.get("learning_rate", 1e-3)))
    weight_decay = float(opt.get("weight_decay", 0.0))
    clip_norm = float(opt.get("clip_norm", 0.0))
    muon_lr_mult = float(opt.get("muon_lr_mult", 20.0))
    muon_momentum = float(opt.get("muon_momentum", 0.95))
    muon_ns_steps = int(opt.get("muon_ns_steps", opt.get("muon_steps", 5)))
    inv_m = 1.0 / float(num_microbatches)

    # Phase 3a (optional): local squared norm of averaged unique-owned gradients.
    local_gnorm_id: str | None = None
    global_gnorm_const = "__global_gnorm_sq__"
    if clip_norm > 0.0:
        constants[global_gnorm_const] = np.zeros((1, 1), dtype=np.float32)
        if unique_params:
            ss_inputs: list[Input] = []
            for p in unique_params:
                sh = weights[p].shape
                avg_n = f"__gn_avg_{p}"
                ss_n = f"__gn_ss_{p}"
                tasks.append(
                    Task(avg_n, "scale", [Input(acc_const_names[p])], sh, {"factor": inv_m})
                )
                tasks.append(Task(ss_n, "sum_squares", [Input(avg_n)], (1, 1)))
                ss_inputs.append(Input(ss_n))
            local_gnorm_id = "__local_gnorm_sq__"
            tasks.append(Task(local_gnorm_id, "add_many", ss_inputs, (1, 1)))
            phase_markers["gnorm_end"] = local_gnorm_id
        else:
            phase_markers["gnorm_end"] = bwd_last_id

    # Phase 3b: on-GPU optimizer step over averaged (and globally clipped) gradients.
    parameters = {p: p for p in stage_params}
    opt_grads: dict[str, str] = {}
    for p in stage_params:
        sh = weights[p].shape
        avg_id = f"__opt_avg_{p}"
        tasks.append(
            Task(avg_id, "scale", [Input(acc_const_names[p])], sh, {"factor": inv_m})
        )
        if clip_norm > 0.0:
            clip_id = f"__opt_clip_{p}"
            tasks.append(
                Task(
                    clip_id,
                    "clip_gradient",
                    [Input(avg_id), Input(global_gnorm_const)],
                    sh,
                    {"clip_norm": clip_norm},
                )
            )
            opt_grads[p] = clip_id
        else:
            opt_grads[p] = avg_id

    raw_state_params = {
        "m": {p: f"adam_m_{p}" for p in stage_params},
        "v": {p: f"adam_v_{p}" for p in stage_params},
    }
    updates = (
        append_whole_tensor_optimizer(
            tasks,
            {p: weights[p].shape for p in stage_params},
            parameters,
            raw_state_params,
            opt_grads,
            learning_rate=lr,
            optimizer=opt_kind,
            beta1=float(opt.get("beta1", 0.9)),
            beta2=float(opt.get("beta2", 0.98)),
            epsilon=float(opt.get("epsilon", 1e-8)),
            weight_decay=weight_decay,
            clip_norm=0.0,  # Global clipping already applied above.
            step=1,
            muon_momentum=muon_momentum,
            muon_ns_steps=muon_ns_steps,
            muon_lr_mult=muon_lr_mult,
        )
        if stage_params
        else {}
    )
    state_parameters = {
        kind: {
            p: sid for p, sid in raw_state_params[kind].items() if sid in updates
        }
        for kind in ("m", "v")
    }
    moments = {
        kind: {p: np.zeros_like(weights[p]) for p in state_parameters[kind]}
        for kind in ("m", "v")
    }
    plan = StepPlan(
        tasks,
        constants,
        parameters,
        updates,
        loss_id,
        1,
        state_parameters,
    )
    keep_ids = set(b_outputs) | set(dh_in_ids.values())
    if local_gnorm_id is not None:
        keep_ids.add(local_gnorm_id)

    return {
        "plan": plan,
        "weights": weights,
        "moments": moments,
        "keep_ids": keep_ids,
        "phase_markers": phase_markers,
        "phase_copy_backs": phase_copy_backs,
        "zero_constants_at_end": list(acc_const_names.values()),
        "boundary_inputs": b_inputs,
        "boundary_outputs": b_outputs,
        "dh_out_const_names": dh_out_const_names,
        "dh_in_ids": dh_in_ids,
        "acc_const_names": acc_const_names,
        "tied_parameters": tied_params,
        "unique_parameters": unique_params,
        "local_gnorm_id": local_gnorm_id,
        "global_gnorm_const": global_gnorm_const,
        "clip_norm": clip_norm,
        "optimizer_spec": dict(opt),
        "node_range": st["node_range"],
        "stage_id": stage_id,
        "num_stages": num_stages,
        "has_loss": is_last,
    }


def _send_sparse_or_dense(
    chan: P2PChannel,
    tensors: dict[str, np.ndarray],
    *,
    tag: int,
    dtype: str = "f32le",
    sparse_threshold: float = 0.5,
) -> dict[str, Any]:
    """Send 2D tensors using exact active-row sparse packing when <50% of rows are non-zero."""
    payload: dict[str, np.ndarray] = {}
    sparse_meta: dict[str, dict[str, Any]] = {}
    dense_keys: list[str] = []
    stats = {"sparse_tensors": 0, "dense_tensors": 0, "rows_sent": 0, "rows_total": 0}
    for k, arr_in in tensors.items():
        arr = np.asarray(arr_in, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 64:
            rows, cols = arr.shape
            stats["rows_total"] += rows
            nz_idx = np.flatnonzero(np.any(arr != 0.0, axis=1))
            if len(nz_idx) < int(rows * sparse_threshold):
                sparse_meta[k] = {"shape": [int(rows), int(cols)], "nnz": int(len(nz_idx))}
                stats["sparse_tensors"] += 1
                stats["rows_sent"] += int(len(nz_idx))
                if len(nz_idx) > 0:
                    payload[f"{k}__idx"] = nz_idx.astype(np.float32).reshape(1, -1)
                    payload[f"{k}__val"] = arr[nz_idx]
                continue
            stats["rows_sent"] += rows
        dense_keys.append(k)
        payload[k] = arr
        stats["dense_tensors"] += 1

    # Encode sparse index arrays in exact f32le (lossless up to 16.7M rows) and values in wire dtype.
    meta = {"sparse": sparse_meta, "dense": dense_keys, "tag": int(tag)}
    orig_shapes: dict[str, list[int]] = {}
    f64_payload: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    for k, arr in payload.items():
        orig_shapes[k] = list(arr.shape)
        a64 = np.asarray(arr, dtype=np.float64)
        if a64.ndim == 0:
            a64 = a64.reshape(1, 1)
        elif a64.ndim == 1:
            a64 = a64.reshape(1, -1)
        f64_payload[k] = a64
        dtypes[k] = "f32le" if k.endswith("__idx") else dtype
    meta["orig_shapes"] = orig_shapes

    from ygaraty.training import tensor_transport

    t0 = time.perf_counter()
    media_type, frame = tensor_transport.encode_http(meta, f64_payload, dtypes=dtypes)
    is_stream = 1 if media_type == tensor_transport.CONTENT_TYPE_STREAM else 0
    chan.flush_sends()
    with chan._send_lock:
        chan.sock.sendall(struct.pack("<BI", is_stream, len(frame)) + frame)
        chan.bytes_sent += 5 + len(frame)
        chan.comm_seconds += time.perf_counter() - t0
    return stats


def _recv_sparse_or_dense_into(
    chan: P2PChannel,
    target: dict[str, np.ndarray] | None,
    *,
    expected_tag: int,
    accumulate: bool = True,
) -> dict[str, np.ndarray]:
    """Receive a sparse-or-dense tensor bundle and accumulate or assign into ``target``."""
    meta, raw = chan.recv_bundle(expected_tag=expected_tag)
    out = (
        {k: np.asarray(v, dtype=np.float64).copy() for k, v in target.items()}
        if target is not None
        else {}
    )
    for k in meta.get("dense", ()):
        arr = np.asarray(raw[k], dtype=np.float64)
        if accumulate and k in out:
            out[k] = out[k] + arr
        else:
            out[k] = arr.copy()
    for k, sm in (meta.get("sparse") or {}).items():
        shape = tuple(int(d) for d in sm["shape"])
        nnz = int(sm["nnz"])
        if not accumulate or k not in out:
            out[k] = np.zeros(shape, dtype=np.float64)
        if nnz > 0:
            idx = np.rint(raw[f"{k}__idx"].ravel()).astype(np.int64)
            vals = np.asarray(raw[f"{k}__val"], dtype=np.float64).reshape(nnz, shape[1])
            out[k][idx] += vals
    return out


def _merge_sparse_stats(dst: dict[str, int] | None, src: dict[str, Any]) -> None:
    if dst is None:
        return
    for k in ("sparse_tensors", "dense_tensors", "rows_sent", "rows_total"):
        dst[k] = dst.get(k, 0) + int(src.get(k, 0))


def _chain_sum_tensors(
    stage_id: int,
    num_stages: int,
    prev_chan: P2PChannel | None,
    next_chan: P2PChannel | None,
    local_tensors: dict[str, np.ndarray],
    *,
    tag: int,
    dtype: str = "f32le",
    use_sparse: bool = False,
    sparse_stats: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Sum a keyed dict of tensors across all S stages over neighbor P2P channels."""
    if num_stages <= 1 or not local_tensors:
        return {k: np.asarray(v, dtype=np.float32).copy() for k, v in local_tensors.items()}

    # Forward sweep: stage 0 -> 1 -> ... -> S-1
    acc = {k: np.asarray(v, dtype=np.float64).copy() for k, v in local_tensors.items()}
    if stage_id > 0:
        assert prev_chan is not None
        if use_sparse:
            acc = _recv_sparse_or_dense_into(
                prev_chan, acc, expected_tag=tag, accumulate=True
            )
        else:
            _, incoming = prev_chan.recv_bundle(expected_tag=tag)
            for k, arr in incoming.items():
                acc[k] = acc[k] + np.asarray(arr, dtype=np.float64)
    if stage_id < num_stages - 1:
        assert next_chan is not None
        if use_sparse:
            _merge_sparse_stats(
                sparse_stats,
                _send_sparse_or_dense(next_chan, acc, tag=tag, dtype=dtype),
            )
        else:
            next_chan.send_bundle(acc, tag=tag, dtype=dtype, async_send=False)

    # Backward broadcast sweep: stage S-1 -> ... -> 1 -> 0
    if stage_id < num_stages - 1:
        assert next_chan is not None
        if use_sparse:
            total = _recv_sparse_or_dense_into(
                next_chan, None, expected_tag=tag + 1, accumulate=False
            )
        else:
            _, total = next_chan.recv_bundle(expected_tag=tag + 1)
    else:
        total = acc
    if stage_id > 0:
        assert prev_chan is not None
        if use_sparse:
            _merge_sparse_stats(
                sparse_stats,
                _send_sparse_or_dense(prev_chan, total, tag=tag + 1, dtype=dtype),
            )
        else:
            prev_chan.send_bundle(total, tag=tag + 1, dtype=dtype, async_send=False)
    return {k: np.asarray(v, dtype=np.float32).copy() for k, v in total.items()}


def _direct_endpoint_sum_tensors(
    stage_id: int,
    num_stages: int,
    tied_chan: P2PChannel,
    local_tensors: dict[str, np.ndarray],
    *,
    tag: int,
    dtype: str = "f32le",
    sparse_stats: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """1-hop direct sync between Stage 0 (sparse embedding) and Stage S-1 (dense lm_head)."""
    if stage_id == 0:
        _merge_sparse_stats(
            sparse_stats,
            _send_sparse_or_dense(tied_chan, local_tensors, tag=tag, dtype=dtype),
        )
        total = _recv_sparse_or_dense_into(
            tied_chan, None, expected_tag=tag + 1, accumulate=False
        )
        return {k: np.asarray(v, dtype=np.float32).copy() for k, v in total.items()}
    if stage_id == num_stages - 1:
        total = _recv_sparse_or_dense_into(
            tied_chan, local_tensors, expected_tag=tag, accumulate=True
        )
        _merge_sparse_stats(
            sparse_stats,
            _send_sparse_or_dense(tied_chan, total, tag=tag + 1, dtype=dtype),
        )
        return {k: np.asarray(v, dtype=np.float32).copy() for k, v in total.items()}
    raise ValueError("_direct_endpoint_sum_tensors only runs on Stage 0 or Stage S-1")


def _sample_recipe_microbatches(
    recipe_bundle,
    data_bundle: dict[str, Any],
    *,
    steps: int,
    num_microbatches: int,
    seed: int,
    split: str = "train",
) -> list[list[dict[str, np.ndarray]]]:
    from ygaraty.training.lan_diloco_transformer import (
        sample_batch_from_arrays,
        sample_schema_batch,
        sample_token_schema_batch,
    )

    rng = np.random.default_rng(seed)
    arrays = data_bundle.get(f"{split}_arrays")
    tokens = data_bundle.get(f"{split}_tokens")
    out: list[list[dict[str, np.ndarray]]] = []
    for _ in range(steps):
        mbs: list[dict[str, np.ndarray]] = []
        for _ in range(num_microbatches):
            if arrays:
                b = sample_batch_from_arrays(
                    arrays,
                    recipe_bundle.input_schema,
                    rng,
                    input_vocabs=recipe_bundle.input_vocabs,
                    target_classes=recipe_bundle.target_classes,
                )
            elif tokens is not None and len(tokens) > 0:
                b = sample_token_schema_batch(
                    tokens,
                    recipe_bundle.input_schema,
                    recipe_bundle.input_vocabs,
                    recipe_bundle.target_classes,
                    rng,
                )
            else:
                b = sample_schema_batch(
                    recipe_bundle.input_schema,
                    recipe_bundle.input_vocabs,
                    recipe_bundle.target_classes,
                    rng,
                )
            mbs.append(b)
        out.append(mbs)
    return out


def run_recipe_pipeline_stage(
    *,
    compiled,
    recipe_bundle,
    stage_id: int,
    num_stages: int,
    steps: int,
    num_microbatches: int,
    data_bundle: dict[str, Any],
    prev_chan: P2PChannel | None,
    next_chan: P2PChannel | None,
    tied_chan: P2PChannel | None = None,
    tied_shortcut_enabled: bool | None = None,
    seed: int = 2026,
    mixed_precision: bool = True,
    backend: str = "auto",
    layer_split: Sequence[int] | None = None,
    stage_capacities: Sequence[float] | None = None,
    wire_dtype: str = "f32le",
    async_p2p: bool = True,
    checkpoint_dir: Path | None = None,
    resume_from: Path | None = None,
    eval_interval: int = 0,
    eval_batches: int = 4,
    return_weights: bool = False,
) -> dict[str, Any]:
    """Execute one stage of a generic ShapeTape-driven S-stage 1F1B pipeline."""
    stage_info = build_recipe_pipeline_stage(
        compiled,
        stage_id,
        num_stages,
        num_microbatches=num_microbatches,
        seed=seed,
        layer_split=layer_split,
        stage_capacities=stage_capacities,
    )
    plan = stage_info["plan"]
    weights = stage_info["weights"]
    moments = stage_info["moments"]
    b_inputs: list[str] = stage_info["boundary_inputs"]
    b_outputs: list[str] = stage_info["boundary_outputs"]
    dh_out_consts: dict[str, str] = stage_info["dh_out_const_names"]
    dh_in_ids: dict[str, str] = stage_info["dh_in_ids"]
    acc_consts: dict[str, str] = stage_info["acc_const_names"]
    tied_params: dict[str, tuple[int, ...]] = stage_info["tied_parameters"]
    clip_norm: float = stage_info["clip_norm"]
    local_gnorm_id: str | None = stage_info["local_gnorm_id"]
    global_gnorm_const: str = stage_info["global_gnorm_const"]
    opt_spec: dict[str, Any] = stage_info["optimizer_spec"]
    is_first = stage_id == 0
    is_last = stage_id == num_stages - 1
    param_count = sum(a.size for a in weights.values())

    start_step = 0
    if resume_from is not None and Path(resume_from).is_file():
        weights, loaded_moments, ckpt_meta = load_pipeline_checkpoint(Path(resume_from))
        for kind in ("m", "v"):
            for k in moments[kind]:
                if k in loaded_moments.get(kind, {}):
                    moments[kind][k] = loaded_moments[kind][k]
        start_step = int(ckpt_meta.get("step", 0))

    total_steps_needed = start_step + steps
    all_batches = _sample_recipe_microbatches(
        recipe_bundle,
        data_bundle,
        steps=total_steps_needed,
        num_microbatches=num_microbatches,
        seed=seed + 77,
        split="train",
    )
    train_batches = all_batches[start_step:]
    val_mbs = (
        _sample_recipe_microbatches(
            recipe_bundle,
            data_bundle,
            steps=1,
            num_microbatches=max(1, eval_batches),
            seed=seed + 999,
            split="val",
        )[0]
        if eval_interval > 0
        else []
    )

    schedule = schedule_1f1b(num_stages, num_microbatches)[stage_id]
    tied_shapes = {p: compiled.tape.shapes[p] for p in tied_params}

    ex = open_training_executor(backend=backend, mixed_precision=mixed_precision)
    try:
        compiled_sched = ex.compile_step_schedule(
            plan,
            weights,
            moments,
            keep_ids=stage_info["keep_ids"],
            copy_weights_back=True,
            phase_markers=stage_info["phase_markers"],
            phase_copy_backs=stage_info["phase_copy_backs"],
            zero_constants_at_end=stage_info["zero_constants_at_end"],
        )
        ex.load_compiled_moments(compiled_sched, moments)
        fwd_ops = compiled_sched["phase_ops"]["fwd_end"]
        bwd_ops = compiled_sched["phase_ops"]["bwd_end"]
        gnorm_end = compiled_sched["phase_ops"].get("gnorm_end", bwd_ops)
        opt_start = gnorm_end
        total_ops = compiled_sched["num_ops"]

        def _eval_pipeline() -> float | None:
            ex.set_compiled_dropout(compiled_sched, seed=0, training=False)
            losses: list[float] = []
            for mb_idx, mb_batch in enumerate(val_mbs):
                ex.set_compiled_batch(compiled_sched, mb_batch)
                if not is_first:
                    assert prev_chan is not None
                    _, in_bundle = prev_chan.recv_bundle(expected_tag=40000 + mb_idx)
                    for k in b_inputs:
                        ex.set_compiled_constant(compiled_sched, k, in_bundle[k])
                ex.run_compiled_range(compiled_sched, 0, fwd_ops, download_loss=is_last)
                if is_last:
                    losses.append(
                        float(compiled_sched["arena_np"][compiled_sched["loss_offset"]])
                    )
                else:
                    assert next_chan is not None
                    out_bundle = {
                        k: ex.read_compiled_view(compiled_sched, k) for k in b_outputs
                    }
                    next_chan.send_bundle(
                        out_bundle, tag=40000 + mb_idx, dtype=wire_dtype, async_send=False
                    )
            return float(np.mean(losses)) if losses else None

        step_losses: list[float] = []
        val_losses: list[dict[str, Any]] = []
        tied_sparse_stats: dict[str, int] = {
            "sparse_tensors": 0,
            "dense_tensors": 0,
            "rows_sent": 0,
            "rows_total": 0,
        }
        total_gpu_s = 0.0
        total_comm_s = 0.0
        peak_inflight = 0
        t0 = time.perf_counter()

        for local_idx in range(steps):
            step_idx = start_step + local_idx + 1
            lr_now = _compute_pipeline_lr(opt_spec, step_idx)
            ex.set_compiled_lr(compiled_sched, lr_now)
            ex.set_compiled_step(compiled_sched, step_idx)
            inflight: dict[int, dict[str, np.ndarray]] = {}
            mb_losses: list[float] = []

            for act in schedule:
                kind, mb = act.kind, act.microbatch
                mb_batch = train_batches[local_idx][mb]
                drop_seed = seed + step_idx * 1009 + mb
                if kind == "F":
                    ex.set_compiled_batch(compiled_sched, mb_batch)
                    ex.set_compiled_dropout(
                        compiled_sched, seed=drop_seed, training=True
                    )
                    if not is_first:
                        assert prev_chan is not None
                        tc0 = time.perf_counter()
                        _, in_bundle = prev_chan.recv_bundle(
                            expected_tag=10000 + mb
                        )
                        total_comm_s += time.perf_counter() - tc0
                        inflight[mb] = in_bundle
                        for k in b_inputs:
                            ex.set_compiled_constant(compiled_sched, k, in_bundle[k])
                    else:
                        inflight[mb] = {}
                    peak_inflight = max(peak_inflight, len(inflight))

                    total_gpu_s += ex.run_compiled_range(
                        compiled_sched, 0, fwd_ops, download_loss=is_last
                    )
                    if is_last:
                        mb_losses.append(
                            float(
                                compiled_sched["arena_np"][
                                    compiled_sched["loss_offset"]
                                ]
                            )
                        )
                    else:
                        assert next_chan is not None
                        out_bundle = {
                            k: ex.read_compiled_view(compiled_sched, k)
                            for k in b_outputs
                        }
                        tc0 = time.perf_counter()
                        next_chan.send_bundle(
                            out_bundle,
                            tag=10000 + mb,
                            dtype=wire_dtype,
                            async_send=async_p2p,
                        )
                        total_comm_s += time.perf_counter() - tc0
                else:
                    saved = inflight.pop(mb)
                    ex.set_compiled_batch(compiled_sched, mb_batch)
                    ex.set_compiled_dropout(
                        compiled_sched, seed=drop_seed, training=True
                    )
                    if not is_first:
                        for k in b_inputs:
                            ex.set_compiled_constant(compiled_sched, k, saved[k])
                    if not is_last:
                        assert next_chan is not None
                        tc0 = time.perf_counter()
                        _, dh_out_bundle = next_chan.recv_bundle(
                            expected_tag=20000 + mb
                        )
                        total_comm_s += time.perf_counter() - tc0
                        for out_id in b_outputs:
                            ex.set_compiled_constant(
                                compiled_sched,
                                dh_out_consts[out_id],
                                dh_out_bundle[out_id],
                            )
                    total_gpu_s += ex.run_compiled_range(
                        compiled_sched, 0, bwd_ops, download_loss=False
                    )
                    if not is_first:
                        assert prev_chan is not None
                        dh_in_bundle = {
                            inp_id: ex.read_compiled_view(
                                compiled_sched, dh_in_ids[inp_id]
                            )
                            for inp_id in b_inputs
                        }
                        tc0 = time.perf_counter()
                        prev_chan.send_bundle(
                            dh_in_bundle,
                            tag=20000 + mb,
                            dtype=wire_dtype,
                            async_send=async_p2p,
                        )
                        total_comm_s += time.perf_counter() - tc0

            # Flush any queued async P2P sends before end-of-step collectives.
            tc0 = time.perf_counter()
            if prev_chan is not None:
                prev_chan.flush_sends()
            if next_chan is not None:
                next_chan.flush_sends()
            total_comm_s += time.perf_counter() - tc0

            # 1. Sync tied parameter gradients across owning stages (e.g. tok_emb <-> lm_head).
            #    Uses exact active-row sparse packing automatically (huge win on Stage 0 embeddings!)
            #    and 1-hop direct Stage 0 <-> Stage S-1 shortcut whenever intermediate stages don't own the param.
            if tied_params and num_stages > 1:
                tc0 = time.perf_counter()
                endpoint_only = {
                    p: owners
                    for p, owners in tied_params.items()
                    if set(owners).issubset({0, num_stages - 1})
                }
                chain_tied = {
                    p: owners
                    for p, owners in tied_params.items()
                    if p not in endpoint_only
                }
                shortcut_active = (
                    bool(tied_shortcut_enabled)
                    if tied_shortcut_enabled is not None
                    else (tied_chan is not None)
                )
                if endpoint_only and shortcut_active:
                    if stage_id in (0, num_stages - 1):
                        assert tied_chan is not None
                        local_ep = {
                            p: ex.read_compiled_constant(compiled_sched, acc_consts[p])
                            if p in acc_consts
                            else np.zeros(tied_shapes[p], dtype=np.float32)
                            for p in endpoint_only
                        }
                        synced_ep = _direct_endpoint_sum_tensors(
                            stage_id,
                            num_stages,
                            tied_chan,
                            local_ep,
                            tag=30500,
                            dtype=wire_dtype,
                            sparse_stats=tied_sparse_stats,
                        )
                        for p in endpoint_only:
                            if p in acc_consts:
                                ex.set_compiled_constant(
                                    compiled_sched, acc_consts[p], synced_ep[p]
                                )
                else:
                    chain_tied = dict(tied_params)

                if chain_tied:
                    local_tied: dict[str, np.ndarray] = {}
                    for p in chain_tied:
                        sh = tied_shapes[p]
                        if p in acc_consts:
                            local_tied[p] = ex.read_compiled_constant(
                                compiled_sched, acc_consts[p]
                            )
                        else:
                            local_tied[p] = np.zeros(sh, dtype=np.float32)
                    synced_tied = _chain_sum_tensors(
                        stage_id,
                        num_stages,
                        prev_chan,
                        next_chan,
                        local_tied,
                        tag=30000,
                        dtype=wire_dtype,
                        use_sparse=True,
                        sparse_stats=tied_sparse_stats,
                    )
                    for p in chain_tied:
                        if p in acc_consts:
                            ex.set_compiled_constant(
                                compiled_sched, acc_consts[p], synced_tied[p]
                            )
                total_comm_s += time.perf_counter() - tc0

            # 2. True global L2 gradient norm across all stages when clip_norm > 0.
            if clip_norm > 0.0:
                if gnorm_end > bwd_ops:
                    total_gpu_s += ex.run_compiled_range(
                        compiled_sched,
                        bwd_ops,
                        gnorm_end - bwd_ops,
                        download_loss=False,
                    )
                local_sq = (
                    ex.read_compiled_view(compiled_sched, local_gnorm_id)
                    if local_gnorm_id is not None
                    else np.zeros((1, 1), dtype=np.float32)
                )
                tc0 = time.perf_counter()
                global_sq = _chain_sum_tensors(
                    stage_id,
                    num_stages,
                    prev_chan,
                    next_chan,
                    {"gn": local_sq},
                    tag=31000,
                    dtype="f32le",
                )["gn"]
                total_comm_s += time.perf_counter() - tc0
                ex.set_compiled_constant(
                    compiled_sched, global_gnorm_const, global_sq
                )

            # 3. On-GPU optimizer update (AdamW / Muon / SGD) + zero acc_<p> on GPU.
            total_gpu_s += ex.run_compiled_range(
                compiled_sched, opt_start, total_ops - opt_start, download_loss=False
            )

            if is_last:
                step_losses.append(float(np.mean(mb_losses)))

            val_now = None
            if eval_interval > 0 and (
                (local_idx + 1) % eval_interval == 0 or local_idx + 1 == steps
            ):
                val_now = _eval_pipeline()
                if is_last and val_now is not None:
                    val_losses.append({"step": step_idx, "loss": round(val_now, 6)})

            if checkpoint_dir is not None and local_idx + 1 == steps:
                cur_w = ex.read_compiled_weights(compiled_sched)
                cur_m = {
                    "m": ex.read_compiled_moments(compiled_sched, "m"),
                    "v": ex.read_compiled_moments(compiled_sched, "v"),
                }
                save_pipeline_checkpoint(
                    Path(checkpoint_dir) / f"stage_{stage_id}.npz",
                    cur_w,
                    cur_m,
                    step=step_idx,
                    stage_id=stage_id,
                    num_stages=num_stages,
                    val_loss=val_now,
                )

        final_weights = (
            ex.read_compiled_weights(compiled_sched) if return_weights else None
        )
        wall_s = time.perf_counter() - t0
        total_samples = steps * num_microbatches * int(recipe_bundle.batch_size)
        total_tokens = steps * num_microbatches * int(recipe_bundle.tokens_per_step)
        result = dict(
            recipe=recipe_bundle.name,
            stage=stage_id,
            num_stages=num_stages,
            node_range=list(stage_info["node_range"]),
            boundary_inputs=b_inputs,
            boundary_outputs=b_outputs,
            tied_parameters=sorted(tied_params),
            device=ex.device_name,
            backend=ex.backend,
            optimizer=str(opt_spec.get("kind", opt_spec.get("optimizer", "adam"))),
            stage_params_m=round(param_count / 1e6, 4),
            arena_mb=round(compiled_sched["arena_bytes"] / (1024 * 1024), 2),
            peak_inflight_microbatches=peak_inflight,
            steps=steps,
            final_step=start_step + steps,
            num_microbatches=num_microbatches,
            total_samples=total_samples,
            total_tokens=total_tokens,
            wall_s=round(wall_s, 3),
            gpu_s=round(total_gpu_s, 3),
            comm_s=round(total_comm_s, 3),
            tokens_per_sec=round(total_tokens / max(1e-6, wall_s), 1),
            losses=[round(x, 6) for x in step_losses],
            val_losses=val_losses,
            bytes_sent_mb=round(
                (
                    (next_chan.bytes_sent if next_chan else 0)
                    + (prev_chan.bytes_sent if prev_chan else 0)
                    + (tied_chan.bytes_sent if tied_chan else 0)
                )
                / (1024 * 1024),
                3,
            ),
            bytes_recv_mb=round(
                (
                    (next_chan.bytes_recv if next_chan else 0)
                    + (prev_chan.bytes_recv if prev_chan else 0)
                    + (tied_chan.bytes_recv if tied_chan else 0)
                )
                / (1024 * 1024),
                3,
            ),
        )
        if tied_sparse_stats["rows_total"] > 0:
            result["tied_sync_stats"] = {
                **tied_sparse_stats,
                "density_pct": round(
                    100.0
                    * tied_sparse_stats["rows_sent"]
                    / tied_sparse_stats["rows_total"],
                    2,
                ),
            }
        if return_weights:
            result["weights"] = final_weights
        return result
    finally:
        ex.close()


def _send_json_line(sock: socket.socket, obj: dict[str, Any]) -> None:
    data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("<I", len(data)) + data)


def _recv_json_line(sock: socket.socket) -> dict[str, Any]:
    buf = bytearray()
    while len(buf) < 4:
        chunk = sock.recv(4 - len(buf))
        if not chunk:
            raise ConnectionError("Rendezvous peer closed connection")
        buf.extend(chunk)
    length = struct.unpack("<I", bytes(buf))[0]
    payload = bytearray()
    while len(payload) < length:
        chunk = sock.recv(length - len(payload))
        if not chunk:
            raise ConnectionError("Rendezvous peer closed connection")
        payload.extend(chunk)
    return json.loads(payload.decode("utf-8"))


def open_pipeline_channels_rendezvous(
    *,
    stage_id: int,
    num_stages: int,
    rendezvous_host: str,
    rendezvous_port: int,
    capacity: float = 1.0,
    bind_host: str = "0.0.0.0",
    advertise_host: str = "",
    timeout: float = 60.0,
    include_tied_shortcut: bool = False,
):
    """Zero-config rendezvous: auto-wire S pipeline stages and gather relative capacities.

    Uses an **even-listens / odd-connects** handshake: even stages (0, 2, ...)
    bind ephemeral TCP listeners for their adjacent odd neighbors, while odd
    stages (1, 3, ...) dial outbound only (requiring zero open inbound ports
    behind host firewalls such as Linux ufw).

    When ``include_tied_shortcut=True`` and ``num_stages >= 3``, also opens a
    1-hop direct ``tied_chan`` between Stage 0 and Stage ``S-1`` (Stage 0 listens,
    Stage ``S-1`` dials outbound) so tied ``tok_emb`` <-> ``lm_head`` gradients
    bypass intermediate stages completely.
    """
    if num_stages <= 1:
        if include_tied_shortcut:
            return None, None, [float(capacity)], None
        return None, None, [float(capacity)]

    def _bind_ephemeral() -> tuple[socket.socket, int]:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.settimeout(timeout)
        s.bind((bind_host, 0))
        s.listen(1)
        return s, int(s.getsockname()[1])

    is_even = (stage_id % 2) == 0
    prev_srv: socket.socket | None = None
    next_srv: socket.socket | None = None
    tied_srv: socket.socket | None = None
    prev_port = 0
    next_port = 0
    tied_port = 0
    if is_even:
        if stage_id > 0:
            prev_srv, prev_port = _bind_ephemeral()
        if stage_id < num_stages - 1:
            next_srv, next_port = _bind_ephemeral()
    if include_tied_shortcut and num_stages >= 3 and stage_id == 0:
        tied_srv, tied_port = _bind_ephemeral()

    prev_peer: tuple[str, int] | None = None
    next_peer: tuple[str, int] | None = None
    tied_peer: tuple[str, int] | None = None
    stage_capacities: list[float] = [1.0] * num_stages

    try:
        if stage_id == 0:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.settimeout(timeout)
            srv.bind((bind_host, rendezvous_port))
            srv.listen(num_stages)
            reg: dict[int, dict[str, Any]] = {
                0: {
                    "host": advertise_host,
                    "prev_port": 0,
                    "next_port": next_port,
                    "tied_port": tied_port,
                    "capacity": float(capacity),
                }
            }
            conns: dict[int, socket.socket] = {}
            try:
                while len(reg) < num_stages:
                    conn, addr = srv.accept()
                    conn.settimeout(timeout)
                    msg = _recv_json_line(conn)
                    sid = int(msg["stage_id"])
                    peer_host = str(msg.get("host") or addr[0])
                    if not reg[0]["host"]:
                        # Discover stage 0's LAN IP from the first accepted peer socket.
                        reg[0]["host"] = str(conn.getsockname()[0])
                    reg[sid] = {
                        "host": peer_host,
                        "prev_port": int(msg.get("prev_port", 0)),
                        "next_port": int(msg.get("next_port", 0)),
                        "capacity": float(msg.get("capacity", 1.0)),
                    }
                    conns[sid] = conn
                stage_capacities = [float(reg[s]["capacity"]) for s in range(num_stages)]
                for sid, conn in conns.items():
                    reply: dict[str, Any] = {"stage_capacities": stage_capacities}
                    if sid % 2 == 1:
                        reply["prev_peer"] = {
                            "host": reg[sid - 1]["host"],
                            "port": reg[sid - 1]["next_port"],
                        }
                        if sid + 1 < num_stages:
                            reply["next_peer"] = {
                                "host": reg[sid + 1]["host"],
                                "port": reg[sid + 1]["prev_port"],
                            }
                    if include_tied_shortcut and num_stages >= 3 and sid == num_stages - 1:
                        reply["tied_peer"] = {
                            "host": reg[0]["host"],
                            "port": reg[0]["tied_port"],
                        }
                    _send_json_line(conn, reply)
            finally:
                for conn in conns.values():
                    try:
                        conn.close()
                    except OSError:
                        pass
                srv.close()
        else:
            deadline = time.monotonic() + timeout
            sock: socket.socket | None = None
            last_err: Exception | None = None
            while time.monotonic() < deadline:
                try:
                    sock = socket.create_connection(
                        (rendezvous_host, rendezvous_port), timeout=min(5.0, timeout)
                    )
                    sock.settimeout(timeout)
                    break
                except OSError as exc:
                    last_err = exc
                    time.sleep(0.05)
            if sock is None:
                raise ConnectionError(
                    f"Failed to connect to pipeline rendezvous {rendezvous_host}:{rendezvous_port}: {last_err}"
                )
            try:
                local_ip = advertise_host or sock.getsockname()[0]
                _send_json_line(
                    sock,
                    {
                        "stage_id": int(stage_id),
                        "host": local_ip,
                        "prev_port": prev_port,
                        "next_port": next_port,
                        "capacity": float(capacity),
                    },
                )
                reply = _recv_json_line(sock)
                stage_capacities = [float(c) for c in reply["stage_capacities"]]
                if reply.get("prev_peer") is not None:
                    prev_peer = (
                        str(reply["prev_peer"]["host"]),
                        int(reply["prev_peer"]["port"]),
                    )
                if reply.get("next_peer") is not None:
                    next_peer = (
                        str(reply["next_peer"]["host"]),
                        int(reply["next_peer"]["port"]),
                    )
                if reply.get("tied_peer") is not None:
                    tied_peer = (
                        str(reply["tied_peer"]["host"]),
                        int(reply["tied_peer"]["port"]),
                    )
            finally:
                sock.close()

        prev_holder: list[P2PChannel] = []
        next_holder: list[P2PChannel] = []
        tied_holder: list[P2PChannel] = []
        errs: list[Exception] = []

        def _open_prev():
            try:
                if prev_srv is not None:
                    conn, _ = prev_srv.accept()
                    conn.settimeout(timeout)
                    prev_holder.append(P2PChannel(conn))
                elif prev_peer is not None:
                    prev_holder.append(
                        P2PChannel.connect(prev_peer[0], prev_peer[1], timeout=timeout)
                    )
            except Exception as exc:
                errs.append(exc)

        def _open_next():
            try:
                if next_srv is not None:
                    conn, _ = next_srv.accept()
                    conn.settimeout(timeout)
                    next_holder.append(P2PChannel(conn))
                elif next_peer is not None:
                    next_holder.append(
                        P2PChannel.connect(next_peer[0], next_peer[1], timeout=timeout)
                    )
            except Exception as exc:
                errs.append(exc)

        def _open_tied():
            try:
                if tied_srv is not None:
                    conn, _ = tied_srv.accept()
                    conn.settimeout(timeout)
                    tied_holder.append(P2PChannel(conn))
                elif tied_peer is not None:
                    tied_holder.append(
                        P2PChannel.connect(tied_peer[0], tied_peer[1], timeout=timeout)
                    )
            except Exception as exc:
                errs.append(exc)

        threads = [
            threading.Thread(target=_open_prev, daemon=True),
            threading.Thread(target=_open_next, daemon=True),
            threading.Thread(target=_open_tied, daemon=True),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout + 2.0)
        if errs:
            for c in (*prev_holder, *next_holder, *tied_holder):
                c.close()
            raise errs[0]
        if stage_id > 0 and not prev_holder:
            for c in (*next_holder, *tied_holder):
                c.close()
            raise TimeoutError(f"Stage {stage_id} failed to open prev P2P channel")
        if stage_id < num_stages - 1 and not next_holder:
            for c in (*prev_holder, *tied_holder):
                c.close()
            raise TimeoutError(f"Stage {stage_id} failed to open next P2P channel")
        if (
            include_tied_shortcut
            and num_stages >= 3
            and stage_id in (0, num_stages - 1)
            and not tied_holder
        ):
            for c in (*prev_holder, *next_holder):
                c.close()
            raise TimeoutError(f"Stage {stage_id} failed to open tied shortcut channel")
        prev_ch = prev_holder[0] if prev_holder else None
        next_ch = next_holder[0] if next_holder else None
        tied_ch = tied_holder[0] if tied_holder else None
        if include_tied_shortcut:
            return prev_ch, next_ch, stage_capacities, tied_ch
        return prev_ch, next_ch, stage_capacities
    finally:
        for srv_sock in (prev_srv, next_srv, tied_srv):
            if srv_sock is not None:
                try:
                    srv_sock.close()
                except OSError:
                    pass
