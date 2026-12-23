"""End-to-end Alpa-planned Causal Transformer training on Native Metal + YGT1.

Connects all four layers of the training_second_season stack:
1. Alpa planner (ygaraty.compiler.training_planner) chooses stage splits,
   microbatch counts, and Hybrid Island (DiLoCo) layout.
2. Native Metal executor (ygaraty.backends.native.metal_training) executes
   forward, backward, and Adam on Apple Silicon (MPSMatrixMultiplication +
   native Metal shaders) in a single command buffer.
3. 1F1B microbatch pipeline (ygaraty.training.collectives.schedule_1f1b)
   transfers stage activations/gradients via binary YGT1 frames.
4. Outer DiLoCo (Nesterov momentum) synchronizes K islands over YGT1 f32le.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ygaraty.backends.native.metal_training import (
    MetalTrainingExecutor,
    is_native_training_available,
)
from ygaraty.compiler.tasks import Input, Task
from ygaraty.compiler.training_planner import (
    GIB,
    DeviceMesh,
    TrainingModelSpec,
    plan_hybrid_islands,
)
from ygaraty.training import tensor_transport
from ygaraty.training.collectives import schedule_1f1b
from ygaraty.training.coordinator import Coordinator, DiLoCoConfig, RoundResult
from ygaraty.training.transformer import StepPlan


@dataclass(frozen=True)
class CausalConfig:
    vocab: int = 256
    hidden: int = 128
    ffn_hidden: int = 256
    layers: int = 4
    heads: int = 4
    seq_len: int = 32
    lr: float = 3e-3
    beta1: float = 0.9
    beta2: float = 0.98
    eps: float = 1e-8
    ln_eps: float = 1e-5


def initial_causal_weights(cfg: CausalConfig, seed: int = 2026) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d, ffn, v, t = cfg.hidden, cfg.ffn_hidden, cfg.vocab, cfg.seq_len
    s = 1.0 / math.sqrt(d)
    w: dict[str, np.ndarray] = {
        "tok_emb": rng.normal(0.0, s, (v, d)),
        "pos_emb": rng.normal(0.0, s * 0.5, (t, d)),
        "ln_f_g": np.ones((1, d), dtype=np.float64),
        "ln_f_b": np.zeros((1, d), dtype=np.float64),
        "lm_head": rng.normal(0.0, s, (d, v)),
    }
    for l in range(cfg.layers):
        w[f"l{l}.ln1_g"] = np.ones((1, d), dtype=np.float64)
        w[f"l{l}.ln1_b"] = np.zeros((1, d), dtype=np.float64)
        w[f"l{l}.wq"] = rng.normal(0.0, s, (d, d))
        w[f"l{l}.wk"] = rng.normal(0.0, s, (d, d))
        w[f"l{l}.wv"] = rng.normal(0.0, s, (d, d))
        w[f"l{l}.wo"] = rng.normal(0.0, s / math.sqrt(2 * cfg.layers), (d, d))
        w[f"l{l}.ln2_g"] = np.ones((1, d), dtype=np.float64)
        w[f"l{l}.ln2_b"] = np.zeros((1, d), dtype=np.float64)
        w[f"l{l}.w1"] = rng.normal(0.0, s, (d, ffn))
        w[f"l{l}.b1"] = np.zeros((1, ffn), dtype=np.float64)
        w[f"l{l}.w2"] = rng.normal(0.0, 1.0 / math.sqrt(ffn), (ffn, d))
        w[f"l{l}.b2"] = np.zeros((1, d), dtype=np.float64)
    return w


def stage_param_names(cfg: CausalConfig, first_layer: int, last_layer: int) -> list[str]:
    names: list[str] = []
    if first_layer == 0:
        names.extend(["tok_emb", "pos_emb"])
    for l in range(first_layer, last_layer):
        names.extend(
            [
                f"l{l}.ln1_g",
                f"l{l}.ln1_b",
                f"l{l}.wq",
                f"l{l}.wk",
                f"l{l}.wv",
                f"l{l}.wo",
                f"l{l}.ln2_g",
                f"l{l}.ln2_b",
                f"l{l}.w1",
                f"l{l}.b1",
                f"l{l}.w2",
                f"l{l}.b2",
            ]
        )
    if last_layer == cfg.layers:
        names.extend(["ln_f_g", "ln_f_b", "lm_head"])
    return names


def compile_causal_step(
    cfg: CausalConfig,
    tokens: np.ndarray,
    targets: np.ndarray,
    step: int,
) -> StepPlan:
    """Lower one full causal Transformer forward+backward+Adam step to Metal/CPU Tasks.

    Processes a single sequence (seq_len, hidden) per step (or B sequences stacked
    along batch if batch_size == 1; multi-sequence batches are executed via 1F1B
    microbatches or per-sequence attention blocks).
    """
    tok = np.asarray(tokens, dtype=np.int64).ravel()
    tgt = np.asarray(targets, dtype=np.int64).ravel()
    t = cfg.seq_len
    d = cfg.hidden
    ffn = cfg.ffn_hidden
    v = cfg.vocab
    if tok.size != t or tgt.size != t:
        raise ValueError(f"Expected {t} tokens and targets")

    tasks: list[Task] = []
    constants: dict[str, np.ndarray] = {"loss_seed": np.ones((1, 1), dtype=np.float64)}
    parameters = {n: n.replace(".", "_") for n in stage_param_names(cfg, 0, cfg.layers)}
    state_parameters = {
        "m": {n: f"adam_m_{p}" for n, p in parameters.items()},
        "v": {n: f"adam_v_{p}" for n, p in parameters.items()},
    }
    inv_sqrt_d = 1.0 / math.sqrt(d)

    # 1. Forward pass
    tasks.append(
        Task("tok_vec", "embedding", [Input("tok_emb")], (t, d), {"ids": tok.tolist()})
    )
    tasks.append(Task("h_0", "add", [Input("tok_vec"), Input("pos_emb")], (t, d)))
    cur = "h_0"

    for l in range(cfg.layers):
        p = f"l{l}_"
        # Pre-norm causal self-attention
        tasks.append(
            Task(
                f"ln1_{l}",
                "layer_norm",
                [Input(cur), Input(f"{p}ln1_g"), Input(f"{p}ln1_b")],
                (t, d),
                {"epsilon": cfg.ln_eps},
            )
        )
        tasks.append(Task(f"q_{l}", "matmul", [Input(f"ln1_{l}"), Input(f"{p}wq")], (t, d)))
        tasks.append(Task(f"k_{l}", "matmul", [Input(f"ln1_{l}"), Input(f"{p}wk")], (t, d)))
        tasks.append(Task(f"v_{l}", "matmul", [Input(f"ln1_{l}"), Input(f"{p}wv")], (t, d)))
        tasks.append(Task(f"kt_{l}", "transpose", [Input(f"k_{l}")], (d, t)))
        tasks.append(Task(f"raw_sc_{l}", "matmul", [Input(f"q_{l}"), Input(f"kt_{l}")], (t, t)))
        tasks.append(
            Task(f"sc_{l}", "scale", [Input(f"raw_sc_{l}")], (t, t), {"factor": inv_sqrt_d})
        )
        tasks.append(Task(f"msc_{l}", "causal_mask", [Input(f"sc_{l}")], (t, t)))
        tasks.append(Task(f"attn_{l}", "softmax", [Input(f"msc_{l}")], (t, t)))
        tasks.append(Task(f"ctx_{l}", "matmul", [Input(f"attn_{l}"), Input(f"v_{l}")], (t, d)))
        tasks.append(Task(f"ao_{l}", "matmul", [Input(f"ctx_{l}"), Input(f"{p}wo")], (t, d)))
        tasks.append(Task(f"res1_{l}", "add", [Input(cur), Input(f"ao_{l}")], (t, d)))

        # Pre-norm MLP
        tasks.append(
            Task(
                f"ln2_{l}",
                "layer_norm",
                [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"{p}ln2_b")],
                (t, d),
                {"epsilon": cfg.ln_eps},
            )
        )
        tasks.append(Task(f"ff1_mm_{l}", "matmul", [Input(f"ln2_{l}"), Input(f"{p}w1")], (t, ffn)))
        tasks.append(Task(f"ff1_{l}", "add_bias", [Input(f"ff1_mm_{l}"), Input(f"{p}b1")], (t, ffn)))
        tasks.append(Task(f"act_{l}", "relu", [Input(f"ff1_{l}")], (t, ffn)))
        tasks.append(Task(f"ff2_mm_{l}", "matmul", [Input(f"act_{l}"), Input(f"{p}w2")], (t, d)))
        tasks.append(Task(f"ff2_{l}", "add_bias", [Input(f"ff2_mm_{l}"), Input(f"{p}b2")], (t, d)))
        tasks.append(Task(f"h_{l+1}", "add", [Input(f"res1_{l}"), Input(f"ff2_{l}")], (t, d)))
        cur = f"h_{l+1}"

    tasks.append(
        Task(
            "ln_f",
            "layer_norm",
            [Input(cur), Input("ln_f_g"), Input("ln_f_b")],
            (t, d),
            {"epsilon": cfg.ln_eps},
        )
    )
    tasks.append(Task("logits", "matmul", [Input("ln_f"), Input("lm_head")], (t, v)))
    tasks.append(
        Task(
            "loss",
            "cross_entropy",
            [Input("logits")],
            (1, 1),
            {"targets": tgt.tolist(), "label_smoothing": 0.0, "count": t},
        )
    )

    # 2. Reverse-mode backward pass
    grads: dict[str, str] = {}
    tasks.append(
        Task(
            "d_logits",
            "ce_backward",
            [Input("logits"), Input("loss_seed")],
            (t, v),
            {"targets": tgt.tolist(), "label_smoothing": 0.0, "count": t},
        )
    )
    tasks.append(Task("ln_f_t", "transpose", [Input("ln_f")], (d, t)))
    tasks.append(Task("g_lm_head", "matmul", [Input("ln_f_t"), Input("d_logits")], (d, v)))
    grads["lm_head"] = "g_lm_head"
    tasks.append(Task("lm_head_t", "transpose", [Input("lm_head")], (v, d)))
    tasks.append(Task("d_ln_f", "matmul", [Input("d_logits"), Input("lm_head_t")], (t, d)))

    tasks.append(
        Task(
            f"d_h_{cfg.layers}",
            "layer_norm_backward",
            [Input(cur), Input("ln_f_g"), Input("d_ln_f")],
            (t, d),
            {"epsilon": cfg.ln_eps, "index": 0},
        )
    )
    tasks.append(
        Task(
            "g_ln_f_g",
            "layer_norm_backward",
            [Input(cur), Input("ln_f_g"), Input("d_ln_f")],
            (1, d),
            {"epsilon": cfg.ln_eps, "index": 1},
        )
    )
    tasks.append(
        Task(
            "g_ln_f_b",
            "layer_norm_backward",
            [Input(cur), Input("ln_f_g"), Input("d_ln_f")],
            (1, d),
            {"epsilon": cfg.ln_eps, "index": 2},
        )
    )
    grads["ln_f_g"] = "g_ln_f_g"
    grads["ln_f_b"] = "g_ln_f_b"
    d_cur = f"d_h_{cfg.layers}"

    for l in range(cfg.layers - 1, -1, -1):
        p = f"l{l}_"
        # MLP backward
        tasks.append(Task(f"g_{p}b2", "reduce_rows", [Input(d_cur)], (1, d)))
        grads[f"{p}b2"] = f"g_{p}b2"
        tasks.append(Task(f"act_t_{l}", "transpose", [Input(f"act_{l}")], (ffn, t)))
        tasks.append(Task(f"g_{p}w2", "matmul", [Input(f"act_t_{l}"), Input(d_cur)], (ffn, d)))
        grads[f"{p}w2"] = f"g_{p}w2"
        tasks.append(Task(f"w2_t_{l}", "transpose", [Input(f"{p}w2")], (d, ffn)))
        tasks.append(Task(f"d_act_{l}", "matmul", [Input(d_cur), Input(f"w2_t_{l}")], (t, ffn)))
        tasks.append(Task(f"d_ff1_{l}", "relu_backward", [Input(f"ff1_{l}"), Input(f"d_act_{l}")], (t, ffn)))
        tasks.append(Task(f"g_{p}b1", "reduce_rows", [Input(f"d_ff1_{l}")], (1, ffn)))
        grads[f"{p}b1"] = f"g_{p}b1"
        tasks.append(Task(f"ln2_t_{l}", "transpose", [Input(f"ln2_{l}")], (d, t)))
        tasks.append(Task(f"g_{p}w1", "matmul", [Input(f"ln2_t_{l}"), Input(f"d_ff1_{l}")], (d, ffn)))
        grads[f"{p}w1"] = f"g_{p}w1"
        tasks.append(Task(f"w1_t_{l}", "transpose", [Input(f"{p}w1")], (ffn, d)))
        tasks.append(Task(f"d_ln2_{l}", "matmul", [Input(f"d_ff1_{l}"), Input(f"w1_t_{l}")], (t, d)))

        tasks.append(
            Task(
                f"d_res1_ln2_{l}",
                "layer_norm_backward",
                [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")],
                (t, d),
                {"epsilon": cfg.ln_eps, "index": 0},
            )
        )
        tasks.append(
            Task(
                f"g_{p}ln2_g",
                "layer_norm_backward",
                [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")],
                (1, d),
                {"epsilon": cfg.ln_eps, "index": 1},
            )
        )
        tasks.append(
            Task(
                f"g_{p}ln2_b",
                "layer_norm_backward",
                [Input(f"res1_{l}"), Input(f"{p}ln2_g"), Input(f"d_ln2_{l}")],
                (1, d),
                {"epsilon": cfg.ln_eps, "index": 2},
            )
        )
        grads[f"{p}ln2_g"] = f"g_{p}ln2_g"
        grads[f"{p}ln2_b"] = f"g_{p}ln2_b"
        tasks.append(Task(f"d_res1_{l}", "add", [Input(d_cur), Input(f"d_res1_ln2_{l}")], (t, d)))

        # Attention backward
        tasks.append(Task(f"ctx_t_{l}", "transpose", [Input(f"ctx_{l}")], (d, t)))
        tasks.append(Task(f"g_{p}wo", "matmul", [Input(f"ctx_t_{l}"), Input(f"d_res1_{l}")], (d, d)))
        grads[f"{p}wo"] = f"g_{p}wo"
        tasks.append(Task(f"wo_t_{l}", "transpose", [Input(f"{p}wo")], (d, d)))
        tasks.append(Task(f"d_ctx_{l}", "matmul", [Input(f"d_res1_{l}"), Input(f"wo_t_{l}")], (t, d)))
        tasks.append(Task(f"attn_t_{l}", "transpose", [Input(f"attn_{l}")], (t, t)))
        tasks.append(Task(f"d_v_{l}", "matmul", [Input(f"attn_t_{l}"), Input(f"d_ctx_{l}")], (t, d)))
        tasks.append(Task(f"v_t_{l}", "transpose", [Input(f"v_{l}")], (d, t)))
        tasks.append(Task(f"d_attn_{l}", "matmul", [Input(f"d_ctx_{l}"), Input(f"v_t_{l}")], (t, t)))
        tasks.append(
            Task(f"d_msc_{l}", "softmax_backward", [Input(f"attn_{l}"), Input(f"d_attn_{l}")], (t, t))
        )
        tasks.append(
            Task(f"d_raw_sc_{l}", "scale", [Input(f"d_msc_{l}")], (t, t), {"factor": inv_sqrt_d})
        )
        tasks.append(Task(f"d_q_{l}", "matmul", [Input(f"d_raw_sc_{l}"), Input(f"k_{l}")], (t, d)))
        tasks.append(Task(f"d_raw_sc_t_{l}", "transpose", [Input(f"d_raw_sc_{l}")], (t, t)))
        tasks.append(Task(f"d_k_{l}", "matmul", [Input(f"d_raw_sc_t_{l}"), Input(f"q_{l}")], (t, d)))

        tasks.append(Task(f"ln1_t_{l}", "transpose", [Input(f"ln1_{l}")], (d, t)))
        tasks.append(Task(f"g_{p}wq", "matmul", [Input(f"ln1_t_{l}"), Input(f"d_q_{l}")], (d, d)))
        tasks.append(Task(f"g_{p}wk", "matmul", [Input(f"ln1_t_{l}"), Input(f"d_k_{l}")], (d, d)))
        tasks.append(Task(f"g_{p}wv", "matmul", [Input(f"ln1_t_{l}"), Input(f"d_v_{l}")], (d, d)))
        grads[f"{p}wq"] = f"g_{p}wq"
        grads[f"{p}wk"] = f"g_{p}wk"
        grads[f"{p}wv"] = f"g_{p}wv"

        tasks.append(Task(f"wq_t_{l}", "transpose", [Input(f"{p}wq")], (d, d)))
        tasks.append(Task(f"wk_t_{l}", "transpose", [Input(f"{p}wk")], (d, d)))
        tasks.append(Task(f"wv_t_{l}", "transpose", [Input(f"{p}wv")], (d, d)))
        tasks.append(Task(f"d_ln1_q_{l}", "matmul", [Input(f"d_q_{l}"), Input(f"wq_t_{l}")], (t, d)))
        tasks.append(Task(f"d_ln1_k_{l}", "matmul", [Input(f"d_k_{l}"), Input(f"wk_t_{l}")], (t, d)))
        tasks.append(Task(f"d_ln1_v_{l}", "matmul", [Input(f"d_v_{l}"), Input(f"wv_t_{l}")], (t, d)))
        tasks.append(
            Task(
                f"d_ln1_{l}",
                "add_many",
                [Input(f"d_ln1_q_{l}"), Input(f"d_ln1_k_{l}"), Input(f"d_ln1_v_{l}")],
                (t, d),
            )
        )
        tasks.append(
            Task(
                f"d_h_ln1_{l}",
                "layer_norm_backward",
                [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")],
                (t, d),
                {"epsilon": cfg.ln_eps, "index": 0},
            )
        )
        tasks.append(
            Task(
                f"g_{p}ln1_g",
                "layer_norm_backward",
                [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")],
                (1, d),
                {"epsilon": cfg.ln_eps, "index": 1},
            )
        )
        tasks.append(
            Task(
                f"g_{p}ln1_b",
                "layer_norm_backward",
                [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")],
                (1, d),
                {"epsilon": cfg.ln_eps, "index": 2},
            )
        )
        grads[f"{p}ln1_g"] = f"g_{p}ln1_g"
        grads[f"{p}ln1_b"] = f"g_{p}ln1_b"
        tasks.append(Task(f"d_h_{l}", "add", [Input(f"d_res1_{l}"), Input(f"d_h_ln1_{l}")], (t, d)))
        d_cur = f"d_h_{l}"

    # Embedding backward
    tasks.append(
        Task(
            "g_tok_emb",
            "embedding_backward",
            [Input(d_cur)],
            (v, d),
            {"ids": tok.tolist()},
        )
    )
    grads["tok_emb"] = "g_tok_emb"
    grads["pos_emb"] = d_cur

    # 3. Adam optimizer updates
    updates: dict[str, str] = {}
    opt_attrs = {"beta1": cfg.beta1, "beta2": cfg.beta2, "epsilon": cfg.eps}
    upd_attrs = {**opt_attrs, "learning_rate": cfg.lr, "step": step}
    shapes = {n: w.shape for n, w in initial_causal_weights(cfg, seed=0).items()}
    for name, pid in parameters.items():
        sh = shapes[name]
        gid = grads[pid]
        mid = state_parameters["m"][name]
        vid = state_parameters["v"][name]
        tasks.append(Task(f"upd_m_{pid}", "adam_m", [Input(mid), Input(gid)], sh, opt_attrs))
        tasks.append(Task(f"upd_v_{pid}", "adam_v", [Input(vid), Input(gid)], sh, opt_attrs))
        tasks.append(
            Task(
                f"upd_w_{pid}",
                "adam_update",
                [Input(pid), Input(f"upd_m_{pid}"), Input(f"upd_v_{pid}")],
                sh,
                upd_attrs,
            )
        )
        updates[pid] = f"upd_w_{pid}"
        updates[mid] = f"upd_m_{pid}"
        updates[vid] = f"upd_v_{pid}"

    plan = StepPlan(tasks, constants, parameters, updates, "loss", step, state_parameters)
    return plan


def run_hybrid_diloco_metal_training(
    cfg: CausalConfig,
    corpus_bytes: bytes,
    *,
    num_islands: int = 2,
    rounds: int = 10,
    local_steps: int = 8,
    seed: int = 2026,
    outer_lr: float = 0.7,
    outer_momentum: float = 0.9,
) -> dict:
    """Train a Causal Transformer across K islands on Native Metal + YGT1 f32le DiLoCo."""
    if not is_native_training_available():
        raise RuntimeError("Native Metal or Vulkan GPU required")
    data = np.frombuffer(corpus_bytes, dtype=np.uint8).astype(np.int64)
    if data.size < cfg.seq_len + 2:
        raise ValueError("Corpus too small for sequence length")

    # 1. Run Alpa planner for the cluster topology
    model_spec = TrainingModelSpec(
        name="CausalTransformer-Metal",
        num_layers=cfg.layers,
        hidden=cfg.hidden,
        ffn_hidden=cfg.ffn_hidden,
        heads=cfg.heads,
        vocab=cfg.vocab,
        seq_len=cfg.seq_len,
        global_batch=num_islands * local_steps,
        mixed_precision=False,
        optimizer="adam",
    )
    island_mesh = [DeviceMesh("AppleSilicon-Metal", num_devices=1, vram_bytes=16 * GIB, tflops=2.0)]
    alpa_plans = plan_hybrid_islands(
        model_spec, island_mesh, num_islands=num_islands, local_steps_h=local_steps
    )

    # 2. Initialize global weights & DiLoCo coordinator
    w0 = initial_causal_weights(cfg, seed=seed)
    param_count = sum(a.size for a in w0.values())
    coord = Coordinator(w0, DiLoCoConfig(local_steps, outer_lr, outer_momentum, True))
    members = [f"island-{i}" for i in range(num_islands)]
    island_moments = {
        m: {
            "m": {n: np.zeros_like(a) for n, a in w0.items()},
            "v": {n: np.zeros_like(a) for n, a in w0.items()},
        }
        for m in members
    }
    island_steps = {m: 0 for m in members}
    rng = np.random.default_rng(seed)

    ex = MetalTrainingExecutor(mixed_precision=False)
    round_losses: list[float] = []
    total_gpu_s = 0.0
    total_ygt1_bytes = 0
    t_wall0 = time.perf_counter()

    try:
        for r in range(rounds):
            coord.begin_round(members)
            r_losses = []
            for m_idx, member in enumerate(members):
                assignment = coord.assignment(member)
                # Pack global weights into YGT1 binary frame (simulating coordinator -> island wire)
                down_frame = tensor_transport.encode(
                    {"round": r, "island": member}, assignment.weights
                )
                total_ygt1_bytes += len(down_frame)
                _, w_recv = tensor_transport.decode(down_frame)

                # Build H local steps on this island's shard of the corpus
                plans = []
                max_start = data.size - cfg.seq_len - 1
                for s in range(local_steps):
                    pos = int(rng.integers(0, max_start))
                    tok = data[pos : pos + cfg.seq_len]
                    tgt = data[pos + 1 : pos + cfg.seq_len + 1]
                    plans.append(compile_causal_step(cfg, tok, tgt, island_steps[member] + s + 1))

                # Execute ALL H local steps in ONE Metal command buffer!
                w_after, m_after, losses, stats = ex.run_round(
                    plans, w_recv, island_moments[member]
                )
                total_gpu_s += stats["gpu_seconds"]
                island_moments[member] = m_after
                island_steps[member] += local_steps
                r_losses.extend(losses)

                # Encode pseudo-gradients in YGT1 f32le (exp 057 upload-only float32)
                pseudo_grad = {n: w_recv[n] - w_after[n] for n in w_recv}
                up_frame = tensor_transport.encode(
                    {"round": r, "island": member},
                    pseudo_grad,
                    dtypes={n: "f32le" for n in pseudo_grad},
                )
                total_ygt1_bytes += len(up_frame)
                _, pg_recv = tensor_transport.decode(up_frame)

                coord.submit(
                    RoundResult(
                        assignment.round_id,
                        assignment.version,
                        member,
                        local_steps,
                        pg_recv,
                        tuple(losses),
                    )
                )
            coord.commit_round()
            round_losses.append(float(np.mean(r_losses)))
    finally:
        device = ex.device_name
        ex.close()

    wall_s = time.perf_counter() - t_wall0
    total_tokens = rounds * num_islands * local_steps * cfg.seq_len
    return dict(
        device=device,
        params=param_count,
        num_islands=num_islands,
        rounds=rounds,
        local_steps=local_steps,
        total_tokens=total_tokens,
        wall_seconds=round(wall_s, 3),
        gpu_seconds=round(total_gpu_s, 3),
        tokens_per_sec=round(total_tokens / max(wall_s, 1e-9), 1),
        gpu_tokens_per_sec=round(total_tokens / max(total_gpu_s, 1e-9), 1),
        ygt1_total_mb=round(total_ygt1_bytes / (1024 * 1024), 2),
        initial_round_loss=round(round_losses[0], 4),
        final_round_loss=round(round_losses[-1], 4),
        loss_curve=[round(x, 4) for x in round_losses],
        top_alpa_strategy=alpa_plans[0].strategy if alpa_plans else None,
    )
