#!/usr/bin/env python3
"""Compare StageIR / TapeInferenceEngine compilation against legacy bespoke runners.

Reports lowering + linking latency and StageIR target coverage (metal, vulkan,
webgpu) for every registered workload in ``ygaraty.serving.workload_registry``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
from ygaraty.serving.workload_registry import list_workloads, resolve_tape_builder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        default="metal,vulkan,webgpu",
        help="Comma-separated link targets to verify.",
    )
    args = parser.parse_args(argv)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    print(f"{'Workload':<20} {'Tape Builder':<44} {'Legacy Runner':<42}")
    print("-" * 108)
    for entry in list_workloads():
        builder = resolve_tape_builder(entry.name)
        status = entry.tape_builder if builder is not None else "MISSING"
        print(f"{entry.name:<20} {status:<44} {entry.legacy_runner or '-':<42}")

    # Quick synthetic compile benchmark across targets using Qwen4 minimal manifest
    from ygaraty.models.qwen.qwen4_tape import build_qwen4_tape

    manifest = {
        "config": {
            "family": "qwen4",
            "layers": 2,
            "hidden": 256,
            "heads": 4,
            "kv_heads": 2,
            "head_dim": 64,
            "context": 512,
            "hc": 4,
            "experts": 4,
            "top_k": 2,
            "recurrent": [True, False],
            "ple_layers": [],
        },
        "tensors": {
            "token_embd.weight": {
                "shape": [1024, 256],
                "dtype": "BF16",
                "nbytes": 524288,
                "offset": 0,
                "shard": 0,
            },
            "output.weight": {
                "shape": [1024, 256],
                "dtype": "Q6_K",
                "nbytes": 262144,
                "offset": 524288,
                "shard": 0,
            },
        },
    }
    t0 = time.perf_counter()
    tape = build_qwen4_tape(manifest, 0, 2)
    ir = lower_tape_to_stage_ir(tape, manifest, first=0, last=2)
    t_lower_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nLower ShapeTape -> StageIR v2: {t_lower_ms:.2f} ms ({len(ir['shaders'])} shaders)")
    for target in targets:
        tl0 = time.perf_counter()
        linked = link_stage_image(ir, target=target)
        tl_ms = (time.perf_counter() - tl0) * 1000.0
        extra = (
            f"wgslSources={len(linked.get('wgslSources', {}))}"
            if target == "webgpu"
            else (
                f"metalSources={len(linked.get('metalSources', {}))}"
                if target == "metal"
                else f"shaders={len(linked.get('shaders', []))}"
            )
        )
        print(f"  link({target:<6}) -> {linked['target']:<14} {tl_ms:6.2f} ms ({extra})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
