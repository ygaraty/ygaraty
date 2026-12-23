"""Test A: Apples-to-apples local Fashion-MNIST benchmark vs 450b147 (Apple M1).

Reproduces the exact research/coordinator-overhead-local.md workload:
  - Real Fashion-MNIST, 3,072 samples/trial, 3 seeds (2026, 2027, 2028)
  - ConvNet 8/16/16 residual, Muon (lr=0.02, aux Adam 0.001, outer Nesterov 0.7/0.9)
  - Batch 16, 8 local steps (24 rounds for 1 worker, 6 rounds for 4 workers)
  - Eval 256 test images every 1,536 samples, full HTTP TrainingSession + checkpoint.json
"""

from __future__ import annotations

import json
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import uvicorn

from ygaraty.training.datasets import load_dataset
from ygaraty.training.native_client import contribute_native
from ygaraty.training.server import create_app
from ygaraty.training.session import TrainingConfig, TrainingSession
from ygaraty.training.trainer import Trainer


def _run_native_trial(dataset, *, num_workers: int, seed: int, rounds: int, eval_interval: int):
    cfg = TrainingConfig(
        num_workers=num_workers,
        rounds=rounds,
        local_steps=8,
        batch_size=16,
        channels=(8, 16, 16),
        optimizer="muon",
        learning_rate=0.001,
        muon_learning_rate=0.02,
        muon_momentum=0.95,
        muon_steps=5,
        outer_learning_rate=0.7,
        momentum=0.9,
        seed=seed,
        eval_examples=256,
        eval_interval=eval_interval,
        precision="webgpu",
    )
    with tempfile.TemporaryDirectory() as run_dir:
        session = TrainingSession(cfg, dataset, run_dir)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(session), log_level="error"))
        srv_thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        srv_thread.start()
        deadline = time.monotonic() + 10.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)

        worker_reports: list[dict] = []
        errors: list[Exception] = []

        def launch_worker(idx: int):
            try:
                rep = contribute_native(
                    f"http://127.0.0.1:{port}",
                    session.join_token,
                    client_id=f"native-m1-worker-{idx:016}",
                )
                worker_reports.append(rep)
            except Exception as exc:
                errors.append(exc)

        t0 = time.perf_counter()
        threads = [threading.Thread(target=launch_worker, args=(i,)) for i in range(num_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120.0)
        elapsed = time.perf_counter() - t0

        server.should_exit = True
        srv_thread.join(5.0)
        sock.close()

        if errors:
            raise errors[0]
        final_eval = session.metrics[-1]["evaluation"]
        return dict(
            seed=seed,
            num_workers=num_workers,
            elapsed_seconds=round(elapsed, 3),
            gpu_seconds=round(sum(r["gpu_seconds"] for r in worker_reports), 3),
            http_mb=round(sum(r["http_bytes"] for r in worker_reports) / (1024 * 1024), 2),
            final_loss=round(final_eval["loss"], 4),
            final_accuracy=round(final_eval["accuracy"], 4),
            device=worker_reports[0]["device"],
            backend=worker_reports[0]["backend"],
        )


def _verify_parity(dataset):
    cfg = TrainingConfig(
        num_workers=1,
        rounds=2,
        local_steps=2,
        batch_size=8,
        channels=(8, 16, 16),
        optimizer="muon",
        seed=2026,
        eval_examples=32,
        eval_interval=2,
        precision="webgpu",
    )
    with tempfile.TemporaryDirectory() as d_nat, tempfile.TemporaryDirectory() as d_ref:
        s_nat = TrainingSession(cfg, dataset, d_nat)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(s_nat), log_level="error"))
        t = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        t.start()
        while not server.started:
            time.sleep(0.01)
        try:
            contribute_native(f"http://127.0.0.1:{port}", s_nat.join_token, client_id="parity-check-worker-00001")
        finally:
            server.should_exit = True
            t.join(5.0)
            sock.close()

        # Exact Python float64 reference replay
        s_ref = TrainingSession(cfg, dataset, d_ref)
        cred = s_ref.join(s_ref.join_token, "ref-worker-000000000001")
        for _ in range(2):
            w, tok = cred["worker"], cred["token"]
            bundle = s_ref.assignment(w, tok)
            tr = Trainer(w, s_ref.recipe)
            tr.restore(bundle["optimizer"], s_ref.coordinator.weights)
            res = tr.run_round(
                s_ref.coordinator.assignment(w),
                s_ref.dataset.batches(0, 1, tr.step, cfg.local_steps, cfg.batch_size, cfg.seed),
            )
            s_ref.submit(w, tok, dict(result=res.describe(), optimizer=tr.checkpoint()))

        max_err = max(
            float(np.max(np.abs(s_nat.coordinator.weights[n] - s_ref.coordinator.weights[n])))
            for n in s_ref.coordinator.weights
        )
        assert max_err < 5e-5, f"Parity failed: max_err={max_err}"
        return max_err


def _run_deno_trial(seed: int, num_workers: int, rounds: int, eval_interval: int):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "deno.json"
        cmd = [
            sys.executable,
            "tools/training_e2e.py",
            "--training-run",
            "--runtime",
            "deno",
            "--precision",
            "webgpu",
            "--dataset",
            "fashion-mnist",
            "--num-workers",
            str(num_workers),
            "--rounds",
            str(rounds),
            "--local-steps",
            "8",
            "--batch-size",
            "16",
            "--channels",
            "8",
            "16",
            "16",
            "--optimizer",
            "muon",
            "--eval-examples",
            "256",
            "--eval-interval",
            str(eval_interval),
            "--seed",
            str(seed),
            "--timeout",
            "180",
            "--output",
            str(out),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rep = json.loads(out.read_text())
        final_eval = rep["metrics"][-1]["evaluation"]
        return dict(
            seed=seed,
            num_workers=num_workers,
            elapsed_seconds=round(rep["seconds"], 3),
            final_loss=round(final_eval["loss"], 4),
            final_accuracy=round(final_eval["accuracy"], 4),
        )


def main():
    dataset = load_dataset("fashion-mnist", Path.home() / ".cache/ygaraty/datasets")
    parity_err = _verify_parity(dataset)

    seeds = (2026, 2027, 2028)
    native_1w = [_run_native_trial(dataset, num_workers=1, seed=s, rounds=24, eval_interval=12) for s in seeds]
    native_4w = [_run_native_trial(dataset, num_workers=4, seed=s, rounds=6, eval_interval=3) for s in seeds]
    deno_1w = [_run_deno_trial(s, num_workers=1, rounds=24, eval_interval=12) for s in seeds]
    deno_4w = [_run_deno_trial(s, num_workers=4, rounds=6, eval_interval=3) for s in seeds]

    med_nat_1 = statistics.median(r["elapsed_seconds"] for r in native_1w)
    med_nat_4 = statistics.median(r["elapsed_seconds"] for r in native_4w)
    med_deno_1 = statistics.median(r["elapsed_seconds"] for r in deno_1w)
    med_deno_4 = statistics.median(r["elapsed_seconds"] for r in deno_4w)

    summary = dict(
        parity_max_weight_error=parity_err,
        baseline_450b147_deno_json_median_s={"1w": 6.88, "4w": 3.93},
        deno_ygt1_median_s={"1w": round(med_deno_1, 3), "4w": round(med_deno_4, 3)},
        native_metal_ygt1_median_s={"1w": round(med_nat_1, 3), "4w": round(med_nat_4, 3)},
        speedup_vs_450b147={
            "deno_ygt1_1w": round(6.88 / med_deno_1, 2),
            "deno_ygt1_4w": round(3.93 / med_deno_4, 2),
            "native_metal_1w": round(6.88 / med_nat_1, 2),
            "native_metal_4w": round(3.93 / med_nat_4, 2),
        },
        trials=dict(
            native_1w=native_1w,
            native_4w=native_4w,
            deno_1w=deno_1w,
            deno_4w=deno_4w,
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
