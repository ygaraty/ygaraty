"""Benchmark native Apple Metal training executor vs Deno/WebGPU and GEMM peak.

1. ConvNet 8/16/16 Muon DiLoCo: 24 rounds x 8 local steps x batch 16 = 3,072 samples
   (same workload size as research/coordinator-overhead-local.md on Apple M1).
2. Transformer-scale GEMM microbenchmark (FP32 vs mixed-precision FP16-compute/FP32-accum)
   measuring achieved TFLOP/s on Apple Silicon simdgroup_matrix units.
"""

import ctypes
import json
import time

import numpy as np

from ygaraty.backends.native.metal_training import (
    MetalTrainingExecutor,
    YGPointDims,
    YGTrainOp,
    YGViewDesc,
)
from ygaraty.training.convnet_webgpu import ConvBatch, ConvNetRecipe


def bench_convnet_muon(rounds=24, local_steps=8, batch_size=16):
    rng = np.random.default_rng(2026)
    recipe = ConvNetRecipe(
        dict(in_channels=1, height=28, width=28, channels=[8, 16, 16], residual=True),
        optimizer_kind="muon",
    )
    w = recipe.initial_weights(2026)
    mnames = recipe.moment_names()
    m = {k: {n: np.zeros_like(w[n]) for n in mnames[k]} for k in ("m", "v")}
    all_batches = [
        [
            ConvBatch(
                rng.integers(0, 256, (batch_size, 1, 28, 28), dtype=np.uint8),
                rng.integers(0, 10, (batch_size,), dtype=np.int64),
            )
            for _ in range(local_steps)
        ]
        for _ in range(rounds)
    ]

    ex = MetalTrainingExecutor(mixed_precision=False)
    try:
        # Warmup 1 round (triggers Metal shader compilation & template cache).
        warm_plans = [recipe.compile(b, i + 1) for i, b in enumerate(all_batches[0])]
        ex.run_round(warm_plans, w, m)

        t0 = time.perf_counter()
        gpu_s = 0.0
        step = 0
        for r in range(rounds):
            plans = [
                recipe.compile(b, step + i + 1)
                for i, b in enumerate(all_batches[r])
            ]
            w, m, losses, stats = ex.run_round(plans, w, m)
            gpu_s += stats["gpu_seconds"]
            step += local_steps
        wall_s = time.perf_counter() - t0
    finally:
        device = ex.device_name
        ex.close()

    return dict(
        device=device,
        samples=rounds * local_steps * batch_size,
        rounds=rounds,
        local_steps=local_steps,
        batch_size=batch_size,
        wall_seconds=round(wall_s, 3),
        gpu_seconds=round(gpu_s, 3),
        samples_per_sec=round((rounds * local_steps * batch_size) / wall_s, 1),
        vs_450b147_deno_1w_speedup=round(6.88 / wall_s, 2),
        final_loss=round(losses[-1], 4),
    )


def bench_gemm_tflops():
    results = []
    for size in (512, 1024, 2048):
        for mp in (False, True):
            ex = MetalTrainingExecutor(mixed_precision=mp)
            try:
                m = n = k = size
                off_a = 0
                off_b = m * k
                off_c = off_b + k * n
                total_floats = off_c + m * n
                arena_ptr = ex._lib.yg_train_ensure_arena(ex._ctx, total_floats)
                ex._lib.yg_train_ensure_targets(ex._ctx, 16)
                arena_np = np.ctypeslib.as_array(arena_ptr, shape=(total_floats,))
                arena_np[:off_c] = 0.01

                op = YGTrainOp(kind=2 if mp else 1)
                op.u.point = YGPointDims(
                    m=m,
                    n=n,
                    k=k,
                    op=0,
                    a=YGViewDesc(m, k, off_a, k),
                    b=YGViewDesc(k, n, off_b, n),
                    c=YGViewDesc(1, 1, 0, 1),
                    dest=YGViewDesc(m, n, off_c, n),
                )
                reps = 10 if size <= 1024 else 4
                c_ops = (YGTrainOp * reps)(*([op] * reps))
                # Warmup
                assert ex._lib.yg_train_execute_ops(ex._ctx, c_ops, 1) == 0
                t0 = time.perf_counter()
                assert ex._lib.yg_train_execute_ops(ex._ctx, c_ops, reps) == 0
                elapsed = time.perf_counter() - t0
                tflops = (2.0 * m * n * k * reps) / elapsed / 1e12
                results.append(
                    dict(
                        shape=f"{m}x{k}x{n}",
                        mode="fp16_accum_f32" if mp else "fp32",
                        ms_per_gemm=round((elapsed / reps) * 1000, 3),
                        tflops=round(tflops, 2),
                    )
                )
            finally:
                ex.close()
    return results


def main():
    report = dict(
        convnet_muon_3072=bench_convnet_muon(),
        gemm_simdgroup=bench_gemm_tflops(),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
