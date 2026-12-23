"""Batched 3,072-token Transformer update benchmark (Tiny, 30.3M, ~100M) on Metal & Vulkan.

Directly compares native Metal/Vulkan single-command-buffer fused-QKV Transformer
updates against historical 16-CPU DigitalOcean benchmarks:
  - Tiny (1-2M): ~3.0 s/update (exp 038/059)
  - 30.3M: 4.64 s/update (exp 061) / 4.43 s (exp 090), 51.3 GFLOP/s
  - ~100M: 16.3 s/update (exp 038 simulated)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass

import numpy as np

from ygaraty.backends.native.metal_training import MetalTrainingExecutor
from ygaraty.compiler.tasks import Input, Task
from ygaraty.training import tensor_transport
from ygaraty.training.transformer import StepPlan


@dataclass(frozen=True)
class BatchedTransformerSpec:
    name: str
    layers: int
    hidden: int
    ffn: int
    heads: int
    vocab: int
    batch: int
    seq_len: int


TIERS = {
    "tiny": BatchedTransformerSpec("Tiny-2.2M", 4, 256, 512, 4, 2048, 24, 128),
    "30m": BatchedTransformerSpec("30.3M-paper", 6, 512, 2048, 8, 8192, 24, 128),
    "100m": BatchedTransformerSpec("97M-wide", 12, 768, 3072, 12, 8192, 24, 128),
}


def verify_mha_parity():
    """Verify fused QKV causal MHA forward + backward on Metal/Vulkan vs float64 NumPy."""
    rng = np.random.default_rng(7)
    B, T, H, Dh = 2, 16, 4, 8
    D = H * Dh
    qkv = rng.standard_normal((B * T, 3 * D)) * 0.3
    dO = rng.standard_normal((B * T, D)) * 0.3
    scale = 1.0 / math.sqrt(Dh)

    # Exact float64 NumPy reference
    q = qkv[:, :D].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
    k = qkv[:, D : 2 * D].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
    v = qkv[:, 2 * D :].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * scale
    scores = np.where(mask, -1e9, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    out_ref = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(B * T, D)

    dO_h = dO.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
    dv_ref = np.matmul(probs.transpose(0, 1, 3, 2), dO_h)
    dp = np.matmul(dO_h, v.transpose(0, 1, 3, 2))
    ds = probs * (dp - (probs * dp).sum(axis=-1, keepdims=True)) * scale
    dq_ref = np.matmul(ds, k)
    dk_ref = np.matmul(ds.transpose(0, 1, 3, 2), q)
    dqkv_ref = np.concatenate(
        [
            dq_ref.transpose(0, 2, 1, 3).reshape(B * T, D),
            dk_ref.transpose(0, 2, 1, 3).reshape(B * T, D),
            dv_ref.transpose(0, 2, 1, 3).reshape(B * T, D),
        ],
        axis=1,
    )

    tasks = [
        Task("o", "mha_causal_fwd", [Input("qkv")], (B * T, D), {"seq_len": T, "head_dim": Dh, "scale": scale}),
        Task("dqkv", "mha_causal_bwd", [Input("qkv"), Input("dO")], (B * T, 3 * D), {"seq_len": T, "head_dim": Dh, "scale": scale}),
        Task("z", "sum", [Input("o")], (1, 1)),
    ]
    plan = StepPlan(
        tasks,
        {"dO": dO},
        {"qkv": "qkv"},
        {"qkv": "dqkv", "m_o": "o"},
        "z",
        1,
        {"m": {"o": "m_o"}, "v": {}},
    )
    ex = MetalTrainingExecutor(mixed_precision=False)
    try:
        dqkv_gpu, out_m, _, _ = ex.run_round([plan], {"qkv": qkv}, {"m": {"o": np.zeros((B * T, D))}, "v": {}})
    finally:
        ex.close()
    fwd_err = float(np.max(np.abs(out_m["m"]["o"] - out_ref)))
    bwd_err = float(np.max(np.abs(dqkv_gpu["qkv"] - dqkv_ref)))
    assert fwd_err < 1e-5 and bwd_err < 1e-5, f"MHA parity failed: fwd={fwd_err}, bwd={bwd_err}"
    return dict(fwd_err=fwd_err, bwd_err=bwd_err)


def build_batched_step(spec: BatchedTransformerSpec, seed: int = 2026):
    rng = np.random.default_rng(seed)
    BT = spec.batch * spec.seq_len
    D, FFN, V = spec.hidden, spec.ffn, spec.vocab
    Dh = D // spec.heads
    scale = 1.0 / math.sqrt(Dh)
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

    tok = rng.integers(0, V, (BT,), dtype=np.int64)
    tgt = rng.integers(0, V, (BT,), dtype=np.int64)
    parameters = {n: n.replace(".", "_") for n in weights}
    state_parameters = {
        "m": {n: f"adam_m_{p}" for n, p in parameters.items()},
        "v": {n: f"adam_v_{p}" for n, p in parameters.items()},
    }
    tasks: list[Task] = [
        Task("h_0", "embedding", [Input("tok_emb")], (BT, D), {"ids": tok.tolist()})
    ]
    cur = "h_0"
    for l in range(spec.layers):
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

    tasks.append(Task("ln_f", "layer_norm", [Input(cur), Input("ln_f_g"), Input("ln_f_b")], (BT, D), {"epsilon": 1e-5}))
    tasks.append(Task("logits", "matmul", [Input("ln_f"), Input("lm_head")], (BT, V)))
    tasks.append(Task("loss", "cross_entropy", [Input("logits")], (1, 1), {"targets": tgt.tolist(), "label_smoothing": 0.0, "count": BT}))

    grads: dict[str, str] = {}
    tasks.append(Task("d_logits", "ce_backward", [Input("logits"), Input("loss_seed")], (BT, V), {"targets": tgt.tolist(), "label_smoothing": 0.0, "count": BT}))
    tasks.append(Task("ln_f_t", "transpose", [Input("ln_f")], (D, BT)))
    tasks.append(Task("g_lm_head", "matmul", [Input("ln_f_t"), Input("d_logits")], (D, V)))
    grads["lm_head"] = "g_lm_head"
    tasks.append(Task("lm_head_t", "transpose", [Input("lm_head")], (V, D)))
    tasks.append(Task("d_ln_f", "matmul", [Input("d_logits"), Input("lm_head_t")], (BT, D)))
    tasks.append(Task(f"d_h_{spec.layers}", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (BT, D), {"epsilon": 1e-5, "index": 0}))
    tasks.append(Task("g_ln_f_g", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (1, D), {"epsilon": 1e-5, "index": 1}))
    tasks.append(Task("g_ln_f_b", "layer_norm_backward", [Input(cur), Input("ln_f_g"), Input("d_ln_f")], (1, D), {"epsilon": 1e-5, "index": 2}))
    grads["ln_f_g"], grads["ln_f_b"] = "g_ln_f_g", "g_ln_f_b"
    d_cur = f"d_h_{spec.layers}"

    for l in range(spec.layers - 1, -1, -1):
        p = f"l{l}_"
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
        tasks.append(Task(f"d_h_ln1_{l}", "layer_norm_backward", [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (BT, D), {"epsilon": 1e-5, "index": 0}))
        tasks.append(Task(f"g_{p}ln1_g", "layer_norm_backward", [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 1}))
        tasks.append(Task(f"g_{p}ln1_b", "layer_norm_backward", [Input(f"h_{l}"), Input(f"{p}ln1_g"), Input(f"d_ln1_{l}")], (1, D), {"epsilon": 1e-5, "index": 2}))
        grads[f"{p}ln1_g"], grads[f"{p}ln1_b"] = f"g_{p}ln1_g", f"g_{p}ln1_b"
        tasks.append(Task(f"d_h_{l}", "add", [Input(f"d_res1_{l}"), Input(f"d_h_ln1_{l}")], (BT, D)))
        d_cur = f"d_h_{l}"

    tasks.append(Task("g_tok_emb", "embedding_backward", [Input(d_cur)], (V, D), {"ids": tok.tolist()}))
    grads["tok_emb"] = "g_tok_emb"

    updates: dict[str, str] = {}
    opt_attrs = {"beta1": 0.9, "beta2": 0.98, "epsilon": 1e-8}
    upd_attrs = {**opt_attrs, "learning_rate": 3e-4, "step": 1}
    for name, pid in parameters.items():
        sh = weights[name].shape
        gid, mid, vid = grads[pid], state_parameters["m"][name], state_parameters["v"][name]
        tasks.append(Task(f"upd_m_{pid}", "adam_m", [Input(mid), Input(gid)], sh, opt_attrs))
        tasks.append(Task(f"upd_v_{pid}", "adam_v", [Input(vid), Input(gid)], sh, opt_attrs))
        tasks.append(Task(f"upd_w_{pid}", "adam_update", [Input(pid), Input(f"upd_m_{pid}"), Input(f"upd_v_{pid}")], sh, upd_attrs))
        updates[pid], updates[mid], updates[vid] = f"upd_w_{pid}", f"upd_m_{pid}", f"upd_v_{pid}"

    plan = StepPlan(tasks, {"loss_seed": np.ones((1, 1), dtype=np.float32)}, parameters, updates, "loss", 1, state_parameters)
    moments = {k: {n: np.zeros_like(a) for n, a in weights.items()} for k in ("m", "v")}
    return plan, weights, moments


def bench_tier(tier_key: str, *, reps: int = 5, mixed_precision: bool = True):
    spec = TIERS[tier_key]
    plan, weights, moments = build_batched_step(spec)
    param_count = sum(a.size for a in weights.values())
    ex = MetalTrainingExecutor(mixed_precision=mixed_precision)
    try:
        t_comp = time.perf_counter()
        compiled = ex.compile_step_schedule(plan, weights, moments)
        compile_s = time.perf_counter() - t_comp
        # Warmup 1 step
        loss0, _ = ex.step_compiled(compiled, 1)
        step_times = []
        for s in range(2, 2 + reps):
            loss, dt = ex.step_compiled(compiled, s)
            step_times.append(dt)
    finally:
        device, backend = ex.device_name, ex.backend
        ex.close()

    med_s = float(np.median(step_times))
    tokens = spec.batch * spec.seq_len
    flops_per_step = 6.0 * param_count * tokens
    # Chunked YGT1 f32le pseudo-gradient size
    frames = tensor_transport.encode_chunked(
        {"tier": tier_key}, weights, dtypes={k: "f32le" for k in weights}
    )
    ygt1_mb = sum(len(f) for f in frames) / (1024 * 1024)
    return dict(
        tier=spec.name,
        device=device,
        backend=backend,
        mixed_precision=mixed_precision,
        params_m=round(param_count / 1e6, 2),
        tokens_per_update=tokens,
        arena_mb=round(compiled["arena_bytes"] / (1024 * 1024), 1),
        compile_once_s=round(compile_s, 3),
        median_update_s=round(med_s, 4),
        tokens_per_sec=round(tokens / med_s, 1),
        useful_gflops=round((flops_per_step / med_s) / 1e9, 1),
        ygt1_f32_mb=round(ygt1_mb, 1),
        ygt1_chunks=len(frames),
        loss_start=round(loss0, 4),
        loss_end=round(loss, 4),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiers", nargs="+", choices=list(TIERS), default=["tiny", "30m", "100m"])
    p.add_argument("--reps", type=int, default=4)
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()
    parity = verify_mha_parity()
    results = [bench_tier(t, reps=args.reps, mixed_precision=not args.fp32) for t in args.tiers]
    print(json.dumps(dict(mha_parity=parity, results=results), indent=2))


if __name__ == "__main__":
    main()
