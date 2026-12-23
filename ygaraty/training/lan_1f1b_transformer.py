"""Multi-stage 1F1B Pipeline Causal Transformer on native Metal & Vulkan GPUs.

Splits Transformer layers across S heterogeneous hosts (e.g. Apple M5 Metal ->
AMD Radeon 680M Vulkan -> Apple M1 Metal) connected by persistent TCP YGT1
P2PChannels, executing schedule_1f1b with activation checkpointing (only h_in
kept per in-flight microbatch, bounded by S <= num_microbatches).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ygaraty.backends.native.metal_training import MetalTrainingExecutor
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


def partition_layers(
    total_layers: int,
    num_stages: int,
    *,
    stage_counts: list[int] | None = None,
    stage_capacities: list[float] | None = None,
) -> list[tuple[int, int]]:
    """Partition layers equally, by explicit counts, or by Alpa GPU capacity weights."""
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
    Dh = D // spec.heads
    scale = 1.0 / math.sqrt(Dh)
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

    for l in range(l0, l1):
        p = f"l{l}_"
        tasks.append(Task(f"ln1_{l}", "layer_norm", [Input(cur), Input(f"{p}ln1_g"), Input(f"{p}ln1_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"qkv_{l}", "matmul", [Input(f"ln1_{l}"), Input(f"{p}wqkv")], (BT, 3 * D)))
        tasks.append(Task(f"ctx_{l}", "mha_causal_fwd", [Input(f"qkv_{l}")], (BT, D), {"seq_len": spec.seq_len, "head_dim": Dh, "scale": scale}))
        tasks.append(Task(f"ao_{l}", "matmul", [Input(f"ctx_{l}"), Input(f"{p}wo")], (BT, D)))
        tasks.append(Task(f"res1_{l}", "add", [Input(cur), Input(f"ao_{l}")], (BT, D)))
        tasks.append(Task(f"ln2_{l}", "layer_norm", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"{p}ln2_b")], (BT, D), {"epsilon": 1e-5}))
        tasks.append(Task(f"ff1_{l}", "matmul", [Input(f"ln2_{l}"), Input(f"{p}w1")], (BT, FFN)))
        tasks.append(Task(f"act_{l}", "relu", [Input(f"ff1_{l}")], (BT, FFN)))
        tasks.append(Task(f"ff2_{l}", "matmul", [Input(f"act_{l}"), Input(f"{p}w2")], (BT, D)))
        tasks.append(Task(f"h_{l+1}", "add", [Input(f"res1_{l}"), Input(f"ff2_{l}")], (BT, D)))
        cur = f"h_{l+1}"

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
        p = f"l{l}_"
        h_prev = ("h_in" if (not is_first and l == l0) else f"h_{l}")
        tasks.append(Task(f"act_t_{l}", "transpose", [Input(f"act_{l}")], (FFN, BT)))
        tasks.append(Task(f"g_{p}w2", "matmul", [Input(f"act_t_{l}"), Input(d_cur)], (FFN, D)))
        grads[f"{p}w2"] = f"g_{p}w2"
        tasks.append(Task(f"w2_t_{l}", "transpose", [Input(f"{p}w2")], (D, FFN)))
        tasks.append(Task(f"d_act_{l}", "matmul", [Input(d_cur), Input(f"w2_t_{l}")], (BT, FFN)))
        tasks.append(Task(f"d_ff1_{l}", "relu_backward", [Input(f"ff1_{l}"), Input(f"d_act_{l}")], (BT, FFN)))
        tasks.append(Task(f"ln2_t_{l}", "transpose", [Input(f"ln2_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}w1", "matmul", [Input(f"ln2_t_{l}"), Input(f"d_ff1_{l}")], (D, FFN)))
        grads[f"{p}w1"] = f"g_{p}w1"
        tasks.append(Task(f"w1_t_{l}", "transpose", [Input(f"{p}w1")], (FFN, D)))
        tasks.append(Task(f"d_ln2_{l}", "matmul", [Input(f"d_ff1_{l}"), Input(f"w1_t_{l}")], (BT, D)))
        tasks.append(Task(f"d_res1_ln2_{l}", "layer_norm_backward", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln2_g", "layer_norm_backward", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln2_b", "layer_norm_backward", [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln2_g"], grads[f"{p}ln2_b"] = f"g_{p}ln2_g", f"g_{p}ln2_b"
        tasks.append(Task(f"d_res1_{l}", "add", [Input(d_cur), Input(f"d_res1_ln2_{l}")], (BT, D)))

        tasks.append(Task(f"ctx_t_{l}", "transpose", [Input(f"ctx_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}wo", "matmul", [Input(f"ctx_t_{l}"), Input(f"d_res1_{l}")], (D, D)))
        grads[f"{p}wo"] = f"g_{p}wo"
        tasks.append(Task(f"wo_t_{l}", "transpose", [Input(f"{p}wo")], (D, D)))
        tasks.append(Task(f"d_ctx_{l}", "matmul", [Input(f"d_res1_{l}"), Input(f"wo_t_{l}")], (BT, D)))
        tasks.append(Task(f"d_qkv_{l}", "mha_causal_bwd", [Input(f"qkv_{l}"), Input(f"d_ctx_{l}")], (BT, 3 * D), {"seq_len": spec.seq_len, "head_dim": Dh, "scale": scale}))
        tasks.append(Task(f"ln1_t_{l}", "transpose", [Input(f"ln1_{l}")], (D, BT)))
        tasks.append(Task(f"g_{p}wqkv", "matmul", [Input(f"ln1_t_{l}"), Input(f"d_qkv_{l}")], (D, 3 * D)))
        grads[f"{p}wqkv"] = f"g_{p}wqkv"
        tasks.append(Task(f"wqkv_t_{l}", "transpose", [Input(f"{p}wqkv")], (3 * D, D)))
        tasks.append(Task(f"d_ln1_{l}", "matmul", [Input(f"d_qkv_{l}"), Input(f"wqkv_t_{l}")], (BT, D)))
        tasks.append(Task(f"d_h_ln1_{l}", "layer_norm_backward", [Input(h_prev), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln1_g", "layer_norm_backward", [Input(h_prev), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln1_b", "layer_norm_backward", [Input(h_prev), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln1_g"], grads[f"{p}ln1_b"] = f"g_{p}ln1_g", f"g_{p}ln1_b"
        tasks.append(Task(f"d_h_{l}", "add", [Input(f"d_res1_{l}"), Input(f"d_h_ln1_{l}")], (BT, D)))
        d_cur = f"d_h_{l}"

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
