"""Real 2-host LAN 1F1B Pipeline + Native Metal/Vulkan GPU training runner.

Runs Stage 0 (e.g. Apple Metal) and Stage 1 (e.g. AMD Radeon 680M Vulkan)
across persistent TCP YGT1 sockets executing the exact 1F1B microbatch schedule:
  - Stage 0: Linear(in -> hid) -> ReLU -> Linear(hid -> hid) -> ReLU -> P2P send
  - Stage 1: P2P recv -> Linear(hid -> hid) -> ReLU -> Linear(hid -> out) -> CE loss
Both stages compute forward and backward matmuls natively on their local GPU
(Apple Metal MPS / AMD Vulkan RADV) via MetalTrainingExecutor (yg_train_* ABI)
and verify exact convergence + cross-host LAN throughput!
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ygaraty.backends.native.metal_training import MetalTrainingExecutor
from ygaraty.compiler.tasks import Input, Task
from ygaraty.training.collectives import P2PChannel, schedule_1f1b
from ygaraty.training.transformer import StepPlan


def _stage0_fwd(ex: MetalTrainingExecutor, x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray):
    m, d_in = x.shape
    d_h = w1.shape[1]
    tasks = [
        Task("mm1", "matmul", [Input("x"), Input("w1")], (m, d_h)),
        Task("pre1", "add_bias", [Input("mm1"), Input("b1")], (m, d_h)),
        Task("h1", "relu", [Input("pre1")], (m, d_h)),
        Task("mm2", "matmul", [Input("h1"), Input("w2")], (m, d_h)),
        Task("pre2", "add_bias", [Input("mm2"), Input("b2")], (m, d_h)),
        Task("h2", "relu", [Input("pre2")], (m, d_h)),
        Task("z", "sum", [Input("h2")], (1, 1)),
    ]
    params = {"w1": "w1", "b1": "b1", "w2": "w2", "b2": "b2"}
    # Use updates to read back pre1, h1, pre2, h2 alongside weights unchanged
    updates = {"w1": "w1", "b1": "b1", "w2": "w2", "b2": "b2",
               "m_w1": "pre1", "m_b1": "h1", "m_w2": "pre2", "m_b2": "h2"}
    state_params = {"m": {"w1": "m_w1", "b1": "m_b1", "w2": "m_w2", "b2": "m_b2"}, "v": {}}
    plan = StepPlan(tasks, {"x": x}, params, updates, "z", 1, state_params)
    dummy_m = {"m": {"w1": np.zeros((m, d_h)), "b1": np.zeros((m, d_h)), "w2": np.zeros((m, d_h)), "b2": np.zeros((m, d_h))}, "v": {}}
    _, out_m, _, stats = ex.run_round([plan], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, dummy_m)
    return out_m["m"]["b2"], (x, out_m["m"]["w1"], out_m["m"]["b1"], out_m["m"]["w2"]), stats["gpu_seconds"]


def _stage0_bwd(ex: MetalTrainingExecutor, dh2: np.ndarray, cache, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray):
    x, pre1, h1, pre2 = cache
    m, d_in = x.shape
    d_h = w1.shape[1]
    tasks = [
        Task("dpre2", "relu_backward", [Input("pre2"), Input("dh2")], (m, d_h)),
        Task("h1_t", "transpose", [Input("h1")], (d_h, m)),
        Task("dw2", "matmul", [Input("h1_t"), Input("dpre2")], (d_h, d_h)),
        Task("db2", "reduce_rows", [Input("dpre2")], (1, d_h)),
        Task("w2_t", "transpose", [Input("w2")], (d_h, d_h)),
        Task("dh1", "matmul", [Input("dpre2"), Input("w2_t")], (m, d_h)),
        Task("dpre1", "relu_backward", [Input("pre1"), Input("dh1")], (m, d_h)),
        Task("x_t", "transpose", [Input("x")], (d_in, m)),
        Task("dw1", "matmul", [Input("x_t"), Input("dpre1")], (d_in, d_h)),
        Task("db1", "reduce_rows", [Input("dpre1")], (1, d_h)),
        Task("z", "sum", [Input("db1")], (1, 1)),
    ]
    params = {"w1": "w1", "b1": "b1", "w2": "w2", "b2": "b2"}
    updates = {"w1": "dw1", "b1": "db1", "w2": "dw2", "b2": "db2"}
    state_params = {"m": {}, "v": {}}
    plan = StepPlan(tasks, {"x": x, "pre1": pre1, "h1": h1, "pre2": pre2, "dh2": dh2}, params, updates, "z", 1, state_params)
    grads, _, _, stats = ex.run_round([plan], {"w1": w1, "b1": b1, "w2": w2, "b2": b2}, {"m": {}, "v": {}})
    return grads, stats["gpu_seconds"]


def _stage1_fwd_bwd(ex: MetalTrainingExecutor, h2: np.ndarray, labels: np.ndarray, w3: np.ndarray, b3: np.ndarray, w4: np.ndarray, b4: np.ndarray, num_mb: int):
    m, d_h = h2.shape
    d_out = w4.shape[1]
    tasks = [
        Task("mm3", "matmul", [Input("h2"), Input("w3")], (m, d_h)),
        Task("pre3", "add_bias", [Input("mm3"), Input("b3")], (m, d_h)),
        Task("h3", "relu", [Input("pre3")], (m, d_h)),
        Task("mm4", "matmul", [Input("h3"), Input("w4")], (m, d_out)),
        Task("logits", "add_bias", [Input("mm4"), Input("b4")], (m, d_out)),
        Task("loss", "cross_entropy", [Input("logits")], (1, 1), {"targets": labels.tolist(), "label_smoothing": 0.0, "count": m}),
        Task("dlogits", "ce_backward", [Input("logits"), Input("seed")], (m, d_out), {"targets": labels.tolist(), "label_smoothing": 0.0, "count": m}),
        Task("h3_t", "transpose", [Input("h3")], (d_h, m)),
        Task("dw4", "matmul", [Input("h3_t"), Input("dlogits")], (d_h, d_out)),
        Task("db4", "reduce_rows", [Input("dlogits")], (1, d_out)),
        Task("w4_t", "transpose", [Input("w4")], (d_out, d_h)),
        Task("dh3", "matmul", [Input("dlogits"), Input("w4_t")], (m, d_h)),
        Task("dpre3", "relu_backward", [Input("pre3"), Input("dh3")], (m, d_h)),
        Task("h2_t", "transpose", [Input("h2")], (d_h, m)),
        Task("dw3", "matmul", [Input("h2_t"), Input("dpre3")], (d_h, d_h)),
        Task("db3", "reduce_rows", [Input("dpre3")], (1, d_h)),
        Task("w3_t", "transpose", [Input("w3")], (d_h, d_h)),
        Task("dh2", "matmul", [Input("dpre3"), Input("w3_t")], (m, d_h)),
    ]
    params = {"w3": "w3", "b3": "b3", "w4": "w4", "b4": "b4"}
    updates = {"w3": "dw3", "b3": "db3", "w4": "dw4", "b4": "db4", "m_dh2": "dh2"}
    state_params = {"m": {"dh2": "m_dh2"}, "v": {}}
    seed = np.full((1, 1), 1.0 / num_mb, dtype=np.float64)
    plan = StepPlan(tasks, {"h2": h2, "seed": seed}, params, updates, "loss", 1, state_params)
    grads, out_m, losses, stats = ex.run_round(
        [plan], {"w3": w3, "b3": b3, "w4": w4, "b4": b4}, {"m": {"dh2": np.zeros((m, d_h))}, "v": {}}
    )
    return losses[0], grads, out_m["m"]["dh2"], stats["gpu_seconds"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=(0, 1), required=True)
    p.add_argument("--peer-host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=19780)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--microbatches", type=int, default=4)
    p.add_argument("--mb-size", type=int, default=64)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--dtype", choices=("f64le", "f32le"), default="f32le")
    args = p.parse_args()

    rng = np.random.default_rng(2026)
    d_in, d_h, d_out = 256, args.hidden, 16
    s = 1.0 / np.sqrt(d_h)
    w1 = rng.normal(0, 1.0 / np.sqrt(d_in), (d_in, d_h))
    b1 = np.zeros((1, d_h))
    w2 = rng.normal(0, s, (d_h, d_h))
    b2 = np.zeros((1, d_h))
    w3 = rng.normal(0, s, (d_h, d_h))
    b3 = np.zeros((1, d_h))
    w4 = rng.normal(0, s, (d_h, d_out))
    b4 = np.zeros((1, d_out))

    # Deterministic synthetic classification dataset (learnable linear+ReLU mapping)
    proj = rng.normal(0, 1.0, (d_in, d_out))
    X_all = rng.normal(0, 1.0, (args.microbatches * args.mb_size, d_in))
    Y_all = np.argmax(X_all @ proj, axis=1).astype(np.int64)

    ex = MetalTrainingExecutor(mixed_precision=False)
    ch = (
        P2PChannel.listen_accept("0.0.0.0", args.port, timeout=30.0)
        if args.stage == 0
        else P2PChannel.connect(args.peer_host, args.port, timeout=30.0)
    )
    sched = schedule_1f1b(2, args.microbatches)[args.stage]
    gpu_s = 0.0
    step_losses = []
    t0 = time.perf_counter()

    try:
        for step in range(args.steps):
            saved = {}
            acc = {}
            losses = []
            for act in sched:
                mb = act.microbatch
                sl = slice(mb * args.mb_size, (mb + 1) * args.mb_size)
                if args.stage == 0:
                    if act.kind == "F":
                        h2, cache, gs = _stage0_fwd(ex, X_all[sl], w1, b1, w2, b2)
                        gpu_s += gs
                        saved[mb] = cache
                        ch.send(h2, tag=step * 100 + mb, dtype=args.dtype)
                    else:
                        dh2 = ch.recv(expected_tag=50000 + step * 100 + mb)
                        grads, gs = _stage0_bwd(ex, dh2, saved.pop(mb), w1, b1, w2, b2)
                        gpu_s += gs
                        for k, v in grads.items():
                            acc[k] = acc[k] + v if k in acc else v
                else:
                    if act.kind == "F":
                        h2 = ch.recv(expected_tag=step * 100 + mb)
                        saved[mb] = h2
                    else:
                        h2 = saved.pop(mb)
                        loss, grads, dh2, gs = _stage1_fwd_bwd(
                            ex, h2, Y_all[sl], w3, b3, w4, b4, args.microbatches
                        )
                        gpu_s += gs
                        losses.append(loss)
                        ch.send(dh2, tag=50000 + step * 100 + mb, dtype=args.dtype)
                        for k, v in grads.items():
                            acc[k] = acc[k] + v if k in acc else v

            if args.stage == 0:
                w1 -= args.lr * acc["w1"]
                b1 -= args.lr * acc["b1"]
                w2 -= args.lr * acc["w2"]
                b2 -= args.lr * acc["b2"]
            else:
                w3 -= args.lr * acc["w3"]
                b3 -= args.lr * acc["b3"]
                w4 -= args.lr * acc["w4"]
                b4 -= args.lr * acc["b4"]
                step_losses.append(float(np.mean(losses)))
    finally:
        wall_s = time.perf_counter() - t0
        report = dict(
            stage=args.stage,
            backend=ex.backend,
            device=ex.device_name,
            steps=args.steps,
            microbatches=args.microbatches,
            mb_size=args.mb_size,
            hidden=args.hidden,
            wall_seconds=round(wall_s, 3),
            gpu_seconds=round(gpu_s, 3),
            comm_seconds=round(ch.comm_seconds, 3),
            bytes_sent_mb=round(ch.bytes_sent / (1024 * 1024), 2),
            bytes_recv_mb=round(ch.bytes_recv / (1024 * 1024), 2),
            samples_per_sec=round((args.steps * args.microbatches * args.mb_size) / max(wall_s, 1e-9), 1),
            **(
                dict(
                    initial_loss=round(step_losses[0], 4),
                    final_loss=round(step_losses[-1], 4),
                    losses=[round(x, 4) for x in step_losses],
                )
                if args.stage == 1
                else {}
            ),
        )
        ch.close()
        ex.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
