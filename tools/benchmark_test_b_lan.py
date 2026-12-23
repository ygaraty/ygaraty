"""Test B: 3-GPU heterogeneous LAN Fashion-MNIST benchmark (M1 + M5 + AMD 680M).

Matches the exact research/resident-training-nvidia.md protocol (15,360 samples,
3 seeds, ConvNet 8/16/16 residual, Muon, batch 16, 8 local steps, eval 1,024 test
images every 1,536 training samples) across 3 local LAN GPUs at $0 cloud cost.
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import uvicorn

from ygaraty.training.datasets import load_dataset
from ygaraty.training.native_client import contribute_native
from ygaraty.training.server import create_app
from ygaraty.training.session import TrainingConfig, TrainingSession


def _run_lan_trial(
    dataset,
    *,
    seed: int,
    local_ip: str,
    remotes: list[tuple[str, str, str]],  # (ssh_target, python_bin, remote_dir)
):
    num_workers = 1 + len(remotes)
    assert 15360 % (num_workers * 8 * 16) == 0
    rounds = 15360 // (num_workers * 8 * 16)
    eval_interval = 1536 // (num_workers * 8 * 16)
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
        eval_examples=1024,
        eval_interval=eval_interval,
        precision="webgpu",
    )
    with tempfile.TemporaryDirectory() as run_dir:
        session = TrainingSession(cfg, dataset, run_dir)
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(session), log_level="error"))
        srv_thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        srv_thread.start()
        while not server.started:
            time.sleep(0.01)

        url = f"http://{local_ip}:{port}"
        worker_reports: list[dict] = []
        errors: list[Exception] = []

        def run_local():
            try:
                cmd = [
                    sys.executable,
                    "-m",
                    "ygaraty.training.native_client",
                    "--url",
                    url,
                    "--token",
                    session.join_token,
                    "--client-id",
                    "lan-local-m1-000000000000",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
                if proc.returncode != 0:
                    raise RuntimeError(f"Local M1 failed: {proc.stderr or proc.stdout}")
                worker_reports.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            except subprocess.TimeoutExpired as exc:
                errors.append(RuntimeError(f"Local M1 timeout; stderr={exc.stderr}"))
            except Exception as exc:
                errors.append(exc)

        def run_remote(idx: int, ssh_target: str, py_bin: str, rdir: str):
            try:
                cmd = [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    ssh_target,
                    f"cd {rdir} && PYTHONPATH=. {py_bin} -m ygaraty.training.native_client "
                    f"--url {url} --token {session.join_token} "
                    f"--client-id lan-remote-{idx:016}",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Remote {ssh_target} failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
                    )
                worker_reports.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            except subprocess.TimeoutExpired as exc:
                errors.append(RuntimeError(f"Remote {ssh_target} timeout; stderr={exc.stderr}"))
            except Exception as exc:
                errors.append(exc)

        t0 = time.perf_counter()
        threads = [threading.Thread(target=run_local)]
        for idx, (ssh_target, py_bin, rdir) in enumerate(remotes, start=1):
            threads.append(threading.Thread(target=run_remote, args=(idx, ssh_target, py_bin, rdir)))
        for t in threads:
            t.start()
        for t in threads:
            t.join(180.0)
        wall_s = time.perf_counter() - t0

        server.should_exit = True
        srv_thread.join(5.0)
        sock.close()

        if errors:
            raise RuntimeError(
                f"LAN worker errors (session={session.status(include_metrics=False)}): {errors}"
            )

        # Track first crossing times to loss <= 1.5 and <= 1.0 from round timestamps
        cum_s = 0.0
        time_to_15 = None
        time_to_10 = None
        for rec in session.metrics[1:]:
            cum_s += rec.get("seconds", 0.0)
            ev = rec.get("evaluation")
            if ev:
                if time_to_15 is None and ev["loss"] <= 1.5:
                    time_to_15 = round(cum_s, 3)
                if time_to_10 is None and ev["loss"] <= 1.0:
                    time_to_10 = round(cum_s, 3)

        final_eval = session.metrics[-1]["evaluation"]
        return dict(
            seed=seed,
            num_workers=num_workers,
            rounds=rounds,
            wall_seconds=round(wall_s, 3),
            time_to_loss_1_5=time_to_15,
            time_to_loss_1_0=time_to_10,
            final_loss=round(final_eval["loss"], 4),
            final_accuracy=round(final_eval["accuracy"], 4),
            http_mb=round(sum(r["http_bytes"] for r in worker_reports) / (1024 * 1024), 2),
            devices=[
                dict(
                    device=r["device"],
                    backend=r["backend"],
                    gpu_seconds=round(r["gpu_seconds"], 3),
                )
                for r in worker_reports
            ],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-ip", required=True)
    p.add_argument(
        "--remote",
        action="append",
        default=[],
        help="Spec as user@host:python_bin:remote_dir (repeatable)",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    args = p.parse_args()

    remotes = []
    for spec in args.remote:
        host, py_bin, rdir = spec.split(":", 2)
        remotes.append((host, py_bin, rdir))

    dataset = load_dataset("fashion-mnist", Path.home() / ".cache/ygaraty/datasets")
    trials = [
        _run_lan_trial(dataset, seed=s, local_ip=args.local_ip, remotes=remotes)
        for s in args.seeds
    ]
    med_wall = statistics.median(t["wall_seconds"] for t in trials)
    t15s = [t["time_to_loss_1_5"] for t in trials if t["time_to_loss_1_5"] is not None]
    t10s = [t["time_to_loss_1_0"] for t in trials if t["time_to_loss_1_0"] is not None]
    med_loss = statistics.median(t["final_loss"] for t in trials)
    med_acc = statistics.median(t["final_accuracy"] for t in trials)

    summary = dict(
        samples=15360,
        num_gpus=1 + len(remotes),
        median_wall_seconds=round(med_wall, 3),
        median_time_to_loss_1_5=round(statistics.median(t15s), 3) if t15s else None,
        median_time_to_loss_1_0=round(statistics.median(t10s), 3) if t10s else None,
        reached_loss_1_0=f"{len(t10s)}/{len(trials)}",
        median_final_loss=round(med_loss, 4),
        median_final_accuracy=round(med_acc, 4),
        vs_4x3060_deno_171s_speedup=round(171.27 / med_wall, 2),
        vs_1x3060_pytorch_15s_speedup=round(15.05 / med_wall, 2),
        trials=trials,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
