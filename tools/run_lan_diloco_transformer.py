"""Live 1-GPU vs 3-GPU LAN DiLoCo Transformer benchmark (M1 + M5 + AMD 680M).

Trains real Causal Transformers (Tiny 3.15M and 30M 27.3M) on real text from
this repository using compile-once native Metal/Vulkan schedules and chunked
YGT1 TCP synchronization, comparing 1 GPU (M1) vs 3 heterogeneous LAN GPUs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from ygaraty.training.lan_diloco_transformer import (
    TIERS,
    load_repo_corpus_tokens,
    run_coordinator,
    run_worker_node,
)


def _run_session(
    *,
    tier: str,
    rounds: int,
    local_ip: str,
    local_steps: int,
    remotes: list[tuple[str, str, str, int]],  # (ssh_target, py_bin, rdir, h_steps)
    train_tokens,
    val_tokens,
    seed: int,
    wire_dtype: str = "f32le",
) -> dict:
    num_workers = 1 + len(remotes)
    worker_reports: list[dict] = []
    errors: list[Exception] = []
    threads: list[threading.Thread] = []

    def on_listen(port: int):
        def _local():
            try:
                rep = run_worker_node(
                    "127.0.0.1",
                    port,
                    tier=tier,
                    local_steps=local_steps,
                    seed=seed,
                    mixed_precision=True,
                    wire_dtype=wire_dtype,
                )
                worker_reports.append(rep)
            except Exception as exc:
                import traceback
                traceback.print_exc(file=sys.stderr)
                errors.append(exc)

        t_loc = threading.Thread(target=_local, daemon=True)
        t_loc.start()
        threads.append(t_loc)

        for ssh_target, py_bin, rdir, h_steps in remotes:
            def _rem(st=ssh_target, pb=py_bin, rd=rdir, hs=h_steps):
                try:
                    cmd = [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        st,
                        f"cd {rd} && PYTHONPATH=. {pb} tools/run_lan_diloco_transformer.py "
                        f"--worker --host {local_ip} --port {port} --tier {tier} "
                        f"--local-steps {hs} --seed {seed} --wire-dtype {wire_dtype}",
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                    if proc.returncode != 0:
                        msg = f"Remote {st} failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
                        print(msg, file=sys.stderr, flush=True)
                        raise RuntimeError(msg)
                    worker_reports.append(json.loads(proc.stdout.strip().splitlines()[-1]))
                except Exception as exc:
                    errors.append(exc)

            t_r = threading.Thread(target=_rem, daemon=True)
            t_r.start()
            threads.append(t_r)

    summary = run_coordinator(
        tier=tier,
        num_workers=num_workers,
        rounds=rounds,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        bind_host="0.0.0.0",
        port=0,
        seed=seed,
        wire_dtype=wire_dtype,
        on_listen=on_listen,
    )
    for t in threads:
        t.join(30.0)
    if errors:
        raise RuntimeError(f"Worker errors: {errors}")
    summary["worker_reports"] = worker_reports
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", action="store_true", help="Run as a remote worker node")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--tier", choices=list(TIERS), default="tiny")
    p.add_argument("--local-steps", type=int, default=8)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--local-ip", default="127.0.0.1")
    p.add_argument(
        "--remote",
        action="append",
        default=[],
        help="Spec as user@host:python_bin:remote_dir:local_steps (repeatable)",
    )
    p.add_argument("--compare-1gpu", action="store_true", help="Also run a 1-GPU M1 baseline on the same corpus")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--wire-dtype", choices=["f32le", "f16le"], default="f32le")
    args = p.parse_args()

    if args.worker:
        rep = run_worker_node(
            args.host,
            args.port,
            tier=args.tier,
            local_steps=args.local_steps,
            seed=args.seed,
            mixed_precision=True,
            wire_dtype=args.wire_dtype,
        )
        print(json.dumps(rep))
        return

    repo_root = Path(__file__).resolve().parent.parent
    spec = TIERS[args.tier]
    train_tokens, val_tokens = load_repo_corpus_tokens(repo_root, spec.vocab)

    remotes = []
    for raw in args.remote:
        host, py_bin, rdir, hs = raw.split(":", 3)
        remotes.append((host, py_bin, rdir, int(hs)))

    out: dict = dict(
        tier=spec.name,
        train_tokens_corpus=int(len(train_tokens)),
        val_tokens_corpus=int(len(val_tokens)),
    )
    if args.compare_1gpu:
        # Match roughly the same total tokens on 1 GPU for an apples-to-apples comparison
        total_h = args.local_steps + sum(hs for _, _, _, hs in remotes)
        out["single_gpu"] = _run_session(
            tier=args.tier,
            rounds=args.rounds,
            local_ip=args.local_ip,
            local_steps=total_h if remotes else args.local_steps,
            remotes=[],
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            seed=args.seed,
            wire_dtype=args.wire_dtype,
        )
    out["lan_diloco"] = _run_session(
        tier=args.tier,
        rounds=args.rounds,
        local_ip=args.local_ip,
        local_steps=args.local_steps,
        remotes=remotes,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        seed=args.seed,
        wire_dtype=args.wire_dtype,
    )
    if "single_gpu" in out:
        s1 = out["single_gpu"]
        s3 = out["lan_diloco"]
        out["speedup_vs_1gpu"] = round(s3["tokens_per_sec"] / max(1e-6, s1["tokens_per_sec"]), 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
