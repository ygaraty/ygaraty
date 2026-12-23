"""Live 2- or 3-stage heterogeneous LAN 1F1B Pipeline Transformer runner.

Splits a real Causal Transformer (30M, 97.6M, or 160M) by layers across
heterogeneous Metal & Vulkan GPUs connected by TCP YGT1 P2PChannels.
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

import numpy as np

from ygaraty.training.collectives import P2PChannel
from ygaraty.training.lan_1f1b_transformer import (
    PIPELINE_SPECS,
    run_pipeline_stage,
)
from ygaraty.training.lan_diloco_transformer import load_repo_corpus_tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", choices=list(PIPELINE_SPECS), default="100m")
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--num-stages", type=int, default=3)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--prev-host", default="", help="Host to connect to for stage-1 (or listen if empty)")
    p.add_argument("--prev-port", type=int, default=0)
    p.add_argument("--next-host", default="", help="Host to connect to for stage+1 (or listen if empty)")
    p.add_argument("--next-port", type=int, default=0)
    p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic corpus (no repo scan)")
    p.add_argument("--layer-split", default="", help="Comma-separated uneven layer counts per stage, e.g. 11,6,4")
    p.add_argument("--wire-dtype", choices=["f32le", "f16le"], default="f32le")
    args = p.parse_args()

    spec = PIPELINE_SPECS[args.spec]
    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        pat = rng.integers(0, spec.vocab, size=256, dtype=np.uint32)
        tokens = np.tile(pat, 40)
    else:
        repo_root = Path(__file__).resolve().parent.parent
        tokens, _ = load_repo_corpus_tokens(repo_root, spec.vocab)

    prev_chan: P2PChannel | None = None
    next_chan: P2PChannel | None = None

    # Open adjacent stage links concurrently so multi-stage chains never deadlock on connect/accept
    chans: dict[str, P2PChannel] = {}
    errs: list[Exception] = []

    def _open_prev():
        try:
            if args.prev_port:
                if args.prev_host:
                    chans["prev"] = P2PChannel.connect(args.prev_host, args.prev_port, timeout=60.0)
                else:
                    chans["prev"] = P2PChannel.listen_accept("0.0.0.0", args.prev_port, timeout=60.0)
        except Exception as exc:
            errs.append(exc)

    def _open_next():
        try:
            if args.next_port:
                if args.next_host:
                    chans["next"] = P2PChannel.connect(args.next_host, args.next_port, timeout=60.0)
                else:
                    chans["next"] = P2PChannel.listen_accept("0.0.0.0", args.next_port, timeout=60.0)
        except Exception as exc:
            errs.append(exc)

    t1 = threading.Thread(target=_open_prev)
    t2 = threading.Thread(target=_open_next)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    if errs:
        raise errs[0]
    prev_chan = chans.get("prev")
    next_chan = chans.get("next")

    layer_split = [int(x) for x in args.layer_split.split(",") if x.strip()] if args.layer_split else None
    try:
        res = run_pipeline_stage(
            spec=spec,
            stage_id=args.stage,
            num_stages=args.num_stages,
            steps=args.steps,
            tokens=tokens,
            prev_chan=prev_chan,
            next_chan=next_chan,
            seed=args.seed,
            mixed_precision=not args.fp32,
            layer_split=layer_split,
            wire_dtype=args.wire_dtype,
        )
        print(json.dumps(res, indent=2))
    finally:
        if prev_chan:
            prev_chan.close()
        if next_chan:
            next_chan.close()


if __name__ == "__main__":
    main()
