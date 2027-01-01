"""Native Metal & Vulkan training CLI subcommands for `ygaraty train`.

Subcommands:
  ygaraty train contribute  Join an HTTP DiLoCo session on Metal/Vulkan (no Deno)
  ygaraty train diloco      Run compiled-schedule Transformer DiLoCo over YGT1 TCP
  ygaraty train pipeline    Run a 1F1B Pipeline Transformer stage (Metal/Vulkan)
  ygaraty train plan        Emit an Alpa-style (TP, 1F1B, DiLoCo) cluster plan
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

import numpy as np


def build_contribute_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ygaraty train contribute",
        description="Join a `ygaraty train serve` DiLoCo session using native Metal/Vulkan.",
    )
    p.add_argument("--url", required=True, help="Coordinator URL (e.g. http://192.168.1.10:8000)")
    p.add_argument("--token", required=True, help="Session join token")
    p.add_argument("--client-id", default=None, help="Optional stable worker client ID")
    p.add_argument("--mixed-precision", action="store_true", help="Enable FP16-compute / FP32-accum GEMMs")
    p.add_argument(
        "--backend", choices=["auto", "metal", "vulkan", "hip", "cpu"], default="auto"
    )
    return p


def main_contribute(argv: list[str] | None = None) -> int:
    from ygaraty.training.native_client import contribute_native

    args = build_contribute_parser().parse_args(argv)
    report = contribute_native(
        args.url,
        args.token,
        client_id=args.client_id,
        mixed_precision=args.mixed_precision,
        backend=args.backend,
    )
    print(json.dumps(report, indent=2))
    return 0


def build_diloco_parser() -> argparse.ArgumentParser:
    from ygaraty.training.lan_diloco_transformer import TIERS

    p = argparse.ArgumentParser(
        prog="ygaraty train diloco",
        description="Run synchronous full-replica DiLoCo over chunked YGT1 TCP for any model recipe.",
    )
    p.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="Path to a recipe file (.json, .toml, or .py[:symbol]) describing the model",
    )
    p.add_argument("--worker", action="store_true", help="Run as a remote worker connecting to a coordinator")
    p.add_argument("--tier", choices=list(TIERS), default="tiny", help="Built-in size preset when --recipe is omitted")
    p.add_argument("--host", default="127.0.0.1", help="Coordinator host (worker) or bind address (coordinator)")
    p.add_argument("--port", type=int, default=19800, help="Coordinator TCP port (0 for ephemeral)")
    p.add_argument("--workers", type=int, default=1, help="Total workers in the session (coordinator)")
    p.add_argument("--rounds", type=int, default=4, help="Number of outer DiLoCo rounds")
    p.add_argument("--local-steps", type=int, default=8, help="Local steps per round for this machine")
    p.add_argument("--outer-lr", type=float, default=0.7)
    p.add_argument("--outer-momentum", type=float, default=0.9)
    p.add_argument("--wire-dtype", choices=["f32le", "f16le"], default="f16le")
    p.add_argument("--fp32", action="store_true", help="Disable FP16-compute mixed precision")
    p.add_argument(
        "--backend",
        choices=["auto", "metal", "vulkan", "hip", "cpu"],
        default="auto",
        help="Execution backend for worker / coordinator eval (default: auto)",
    )
    p.add_argument("--corpus", type=Path, default=None, help="Directory of .py/.md text files (defaults to cwd)")
    p.add_argument("--data", type=Path, default=None, help="Path to .npz file with named arrays matching recipe inputs")
    p.add_argument("--dataset", type=str, default=None, help="Named image dataset override (e.g. fashion-mnist, mnist)")
    p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic batches matching recipe inputs")
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional directory to save best/last checkpoints")
    p.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint .npz to resume from")
    p.add_argument("--eval-interval", type=int, default=0, help="Evaluate validation loss every N rounds")
    p.add_argument("--no-local-worker", action="store_true", help="Coordinator only; wait for external workers")
    p.add_argument("--seed", type=int, default=2026)
    return p


def main_diloco(argv: list[str] | None = None) -> int:
    from ygaraty.training.lan_diloco_transformer import (
        TIERS,
        load_recipe_training_data,
        load_repo_corpus_tokens,
        run_coordinator,
        run_worker_node,
    )

    args = build_diloco_parser().parse_args(argv)

    recipe_bundle = None
    spec = None
    if args.recipe:
        from ygaraty.training.recipe_loader import load_recipe_file

        loaded = load_recipe_file(args.recipe)
        recipe_bundle = loaded.to_diloco_bundle()
    else:
        spec = TIERS[args.tier]

    if args.worker:
        rep = run_worker_node(
            args.host,
            args.port,
            tier=args.tier,
            spec=spec,
            recipe_bundle=recipe_bundle,
            local_steps=args.local_steps,
            seed=args.seed,
            mixed_precision=not args.fp32,
            wire_dtype=args.wire_dtype,
            backend=args.backend,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if recipe_bundle is not None:
        resolved = load_recipe_training_data(
            recipe_bundle,
            data_path=args.data,
            dataset_name=args.dataset,
            corpus_root=args.corpus,
            synthetic=args.synthetic,
            seed=args.seed,
        )
        train_tokens = resolved["train_tokens"]
        val_tokens = resolved["val_tokens"]
        train_arrays = resolved["train_arrays"]
        val_arrays = resolved["val_arrays"]
        model_label = recipe_bundle.name
    else:
        corpus_root = args.corpus or Path.cwd()
        train_tokens, val_tokens = load_repo_corpus_tokens(corpus_root, spec.vocab)
        train_arrays, val_arrays = None, None
        model_label = spec.name

    local_err: list[Exception] = []
    local_thread: list[threading.Thread] = []

    def on_listen(actual_port: int):
        print(
            f"[ygaraty train diloco] listening on {args.host}:{actual_port} "
            f"(model={model_label}, workers={args.workers}, wire={args.wire_dtype}, backend={args.backend})",
            file=sys.stderr,
            flush=True,
        )
        if not args.no_local_worker:
            def _run_local():
                try:
                    run_worker_node(
                        "127.0.0.1",
                        actual_port,
                        tier=args.tier,
                        spec=spec,
                        recipe_bundle=recipe_bundle,
                        local_steps=args.local_steps,
                        seed=args.seed,
                        mixed_precision=not args.fp32,
                        wire_dtype=args.wire_dtype,
                        backend=args.backend,
                    )
                except Exception as exc:
                    local_err.append(exc)

            t = threading.Thread(target=_run_local, daemon=True)
            t.start()
            local_thread.append(t)

    summary = run_coordinator(
        tier=args.tier,
        spec=spec,
        recipe_bundle=recipe_bundle,
        num_workers=args.workers,
        rounds=args.rounds,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        train_arrays=train_arrays,
        val_arrays=val_arrays,
        bind_host=args.host,
        port=args.port,
        outer_lr=args.outer_lr,
        outer_momentum=args.outer_momentum,
        seed=args.seed,
        wire_dtype=args.wire_dtype,
        backend=args.backend,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        eval_interval=args.eval_interval,
        on_listen=on_listen,
    )
    for t in local_thread:
        t.join(15.0)
    if local_err:
        raise local_err[0]
    print(json.dumps(summary, indent=2))
    return 0


def build_pipeline_parser() -> argparse.ArgumentParser:
    from ygaraty.training.lan_1f1b_transformer import PIPELINE_SPECS

    p = argparse.ArgumentParser(
        prog="ygaraty train pipeline",
        description="Run one stage of a ShapeTape-driven 1F1B Pipeline over YGT1 TCP for any recipe.",
    )
    p.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="Path to a recipe file (.json, .toml, or .py[:symbol]) describing the model",
    )
    p.add_argument("--spec", choices=list(PIPELINE_SPECS), default="100m", help="Built-in preset when --recipe is omitted")
    p.add_argument("--stage", type=int, required=True, help="Zero-based stage index (0 .. num-stages-1)")
    p.add_argument("--num-stages", type=int, default=3)
    p.add_argument("--microbatches", type=int, default=0, help="Microbatches per global step (0 = recipe default or max(4, num-stages))")
    p.add_argument("--layer-split", default="", help="Comma-separated uneven layer counts, e.g. 11,6,4")
    p.add_argument("--stage-capacities", default="", help="Comma-separated relative device speeds for auto-balanced stage cuts, e.g. 3.1,1.6,1.0")
    p.add_argument("--wire-dtype", choices=["f32le", "f16le"], default="f16le")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--fp32", action="store_true")
    p.add_argument(
        "--backend",
        choices=["auto", "metal", "vulkan", "hip", "cpu"],
        default="auto",
        help="Execution backend for this pipeline stage (default: auto)",
    )
    p.add_argument("--no-async-p2p", action="store_true", help="Disable overlapped background P2P send queue")
    p.add_argument("--rendezvous", default="", help="Auto-wire neighbor P2P channels via Stage 0 rendezvous HOST:PORT (stages 1..S-1)")
    p.add_argument("--rendezvous-port", type=int, default=0, help="Listen port for Stage 0 rendezvous auto-wiring")
    p.add_argument("--capacity", type=float, default=1.0, help="Relative compute speed of this stage for auto-balanced rendezvous splitting")
    p.add_argument("--prev-host", default="", help="Connect to stage-1 host (omit to listen on --prev-port)")
    p.add_argument("--prev-port", type=int, default=0)
    p.add_argument("--next-host", default="", help="Connect to stage+1 host (omit to listen on --next-port)")
    p.add_argument("--next-port", type=int, default=0)
    p.add_argument("--corpus", type=Path, default=None, help="Directory of .py/.md text files")
    p.add_argument("--data", type=Path, default=None, help="Path to .npz file with named arrays matching recipe inputs")
    p.add_argument("--dataset", type=str, default=None, help="Named image dataset override (e.g. fashion-mnist, mnist)")
    p.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic batches matching recipe inputs")
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional directory to save stage_<s>.npz checkpoints")
    p.add_argument("--resume-from", type=Path, default=None, help="Optional stage_<s>.npz checkpoint to resume from")
    p.add_argument("--eval-interval", type=int, default=0, help="Run forward-only validation pass every N steps")
    p.add_argument("--seed", type=int, default=2026)
    return p


def main_pipeline(argv: list[str] | None = None) -> int:
    from ygaraty.training.collectives import P2PChannel
    from ygaraty.training.lan_1f1b_transformer import (
        PIPELINE_SPECS,
        open_pipeline_channels_rendezvous,
        run_pipeline_stage,
        run_recipe_pipeline_stage,
    )
    from ygaraty.training.lan_diloco_transformer import (
        load_recipe_training_data,
        load_repo_corpus_tokens,
    )

    args = build_pipeline_parser().parse_args(argv)

    chans: dict[str, P2PChannel] = {}
    auto_caps: list[float] | None = None
    if args.rendezvous or args.rendezvous_port:
        if args.rendezvous:
            r_host, _, r_port_s = args.rendezvous.rpartition(":")
            r_host = r_host or "127.0.0.1"
            r_port = int(r_port_s)
        else:
            r_host = "127.0.0.1"
            r_port = int(args.rendezvous_port)
        p_ch, n_ch, auto_caps, t_ch = open_pipeline_channels_rendezvous(
            stage_id=args.stage,
            num_stages=args.num_stages,
            rendezvous_host=r_host,
            rendezvous_port=r_port,
            capacity=args.capacity,
            include_tied_shortcut=True,
        )
        if p_ch is not None:
            chans["prev"] = p_ch
        if n_ch is not None:
            chans["next"] = n_ch
        if t_ch is not None:
            chans["tied"] = t_ch
    else:
        errs: list[Exception] = []

        def _open(side: str, host: str, port: int):
            try:
                if port:
                    chans[side] = (
                        P2PChannel.connect(host, port, timeout=60.0)
                        if host
                        else P2PChannel.listen_accept("0.0.0.0", port, timeout=60.0)
                    )
            except Exception as exc:
                errs.append(exc)

        t1 = threading.Thread(target=_open, args=("prev", args.prev_host, args.prev_port))
        t2 = threading.Thread(target=_open, args=("next", args.next_host, args.next_port))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        if errs:
            raise errs[0]

    layer_split = [int(x) for x in args.layer_split.split(",") if x.strip()] if args.layer_split else None
    stage_caps = (
        [float(x) for x in args.stage_capacities.split(",") if x.strip()]
        if args.stage_capacities
        else auto_caps
    )
    try:
        if args.recipe:
            from ygaraty.training.recipe_loader import load_recipe_file

            loaded = load_recipe_file(args.recipe)
            if loaded.is_declarative():
                compiled = loaded.to_shape_tape(backward=False)
                bundle = loaded.to_diloco_bundle()
                num_mb = (
                    args.microbatches
                    if args.microbatches > 0
                    else int(
                        compiled.summary.get(
                            "num_microbatches", max(4, args.num_stages)
                        )
                    )
                )
                data_bundle = load_recipe_training_data(
                    bundle,
                    data_path=args.data,
                    corpus_root=args.corpus,
                    dataset_name=args.dataset,
                    synthetic=args.synthetic,
                    seed=args.seed,
                )
                res = run_recipe_pipeline_stage(
                    compiled=compiled,
                    recipe_bundle=bundle,
                    stage_id=args.stage,
                    num_stages=args.num_stages,
                    steps=args.steps,
                    num_microbatches=num_mb,
                    data_bundle=data_bundle,
                    prev_chan=chans.get("prev"),
                    next_chan=chans.get("next"),
                    tied_chan=chans.get("tied"),
                    tied_shortcut_enabled=bool(
                        (args.rendezvous or args.rendezvous_port)
                        and args.num_stages >= 3
                    ),
                    seed=args.seed,
                    mixed_precision=not args.fp32,
                    backend=args.backend,
                    layer_split=layer_split,
                    stage_capacities=stage_caps,
                    wire_dtype=args.wire_dtype,
                    async_p2p=not args.no_async_p2p,
                    checkpoint_dir=args.checkpoint_dir,
                    resume_from=args.resume_from,
                    eval_interval=args.eval_interval,
                )
                print(json.dumps(res, indent=2))
                return 0
            spec = loaded.to_pipeline_spec()
        else:
            spec = PIPELINE_SPECS[args.spec]

        if args.synthetic:
            rng = np.random.default_rng(args.seed)
            tokens = np.tile(rng.integers(0, spec.vocab, size=256, dtype=np.uint32), 40)
        else:
            tokens, _ = load_repo_corpus_tokens(args.corpus or Path.cwd(), spec.vocab)
        res = run_pipeline_stage(
            spec=spec,
            stage_id=args.stage,
            num_stages=args.num_stages,
            steps=args.steps,
            tokens=tokens,
            prev_chan=chans.get("prev"),
            next_chan=chans.get("next"),
            seed=args.seed,
            mixed_precision=not args.fp32,
            layer_split=layer_split,
            wire_dtype=args.wire_dtype,
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        for c in chans.values():
            c.close()


def build_plan_parser() -> argparse.ArgumentParser:
    from ygaraty.training.lan_1f1b_transformer import PIPELINE_SPECS

    p = argparse.ArgumentParser(
        prog="ygaraty train plan",
        description="Emit an Alpa-style (TP, 1F1B stages, DiLoCo islands) training plan.",
    )
    p.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="Path to a recipe file (.json, .toml, or .py[:symbol]) describing the model",
    )
    p.add_argument("--spec", choices=list(PIPELINE_SPECS), default="160m", help="Built-in preset when --recipe is omitted")
    p.add_argument("--num-islands", type=int, default=1)
    p.add_argument("--devices-per-island", type=int, default=3)
    p.add_argument("--device-tflops", type=float, default=1.0)
    p.add_argument("--device-vram-gb", type=float, default=16.0)
    p.add_argument("--lan-gbps", type=float, default=1.0, help="Intra-island LAN bandwidth in Gbps")
    p.add_argument("--wan-mbps", type=float, default=100.0, help="Inter-island WAN bandwidth in Mbps")
    p.add_argument("--local-steps", type=int, default=32)
    p.add_argument(
        "--stage-capacities",
        default="",
        help="Optional comma-separated relative GPU speeds (e.g. 3.1,1.6,1.0) for uneven 1F1B layer split",
    )
    return p


def main_plan(argv: list[str] | None = None) -> int:
    from ygaraty.compiler.training_planner import (
        DeviceMesh,
        TrainingModelSpec,
        plan_hybrid_islands,
    )
    from ygaraty.training.lan_1f1b_transformer import PIPELINE_SPECS, partition_layers

    args = build_plan_parser().parse_args(argv)

    caps = (
        [float(x) for x in args.stage_capacities.split(",") if x.strip()]
        if args.stage_capacities
        else [1.0] * args.devices_per_island
    )

    if args.recipe:
        from ygaraty.training.recipe_loader import load_recipe_file

        loaded = load_recipe_file(args.recipe)
        if loaded.is_declarative():
            compiled = loaded.to_shape_tape(backward=False)
            s = compiled.summary
            is_transformer = bool(s.get("vocab") and s.get("layers") and s.get("heads"))
            if not is_transformer:
                from ygaraty.compiler.graph.cost import (
                    plan_blocks_to_stages,
                    profile_shape_tape_blocks,
                )

                blocks = profile_shape_tape_blocks(compiled)
                plan_dict = plan_blocks_to_stages(
                    blocks,
                    device_tflops=[args.device_tflops * c for c in caps],
                    device_vram_bytes=[int(args.device_vram_gb * (1024**3))] * len(caps),
                    inter_stage_bw_gb_s=args.lan_gbps / 8.0,
                    num_microbatches=int(s.get("num_microbatches", 4)),
                )
                plan_dict["model"] = compiled.name
                print(json.dumps(plan_dict, indent=2))
                return 0
        ps = loaded.to_pipeline_spec()
    else:
        ps = PIPELINE_SPECS[args.spec]
    model = TrainingModelSpec(
        name=ps.name,
        num_layers=ps.layers,
        hidden=ps.hidden,
        ffn_hidden=ps.ffn,
        heads=ps.heads,
        vocab=ps.vocab,
        seq_len=ps.seq_len,
        global_batch=ps.micro_batch * ps.num_microbatches,
    )
    meshes = [
        DeviceMesh(
            name=f"gpu-{i}",
            num_devices=1,
            vram_bytes=int(args.device_vram_gb * (1024**3)),
            tflops=args.device_tflops * cap,
        )
        for i, cap in enumerate(caps)
    ]
    plans = plan_hybrid_islands(
        model,
        meshes,
        num_islands=args.num_islands,
        local_steps_h=args.local_steps,
        inter_stage_bw_gb_s=args.lan_gbps / 8.0,
        wan_bw_mbps=args.wan_mbps,
    )
    best = plans[0]
    out = dict(
        model=ps.name,
        strategy=best.strategy,
        num_islands=best.num_islands,
        local_steps_h=best.local_steps_h,
        num_stages=len(best.island_plan.stages),
        stage_layer_splits=[
            s.last_layer - s.first_layer for s in best.island_plan.stages
        ],
        microbatches=best.island_plan.num_microbatches,
        peak_vram_gb=round(best.island_plan.peak_vram_bytes / (1024**3), 2),
        effective_step_s=round(best.effective_step_time_s, 3),
        estimated_tokens_per_sec=round(best.tokens_per_sec, 1),
        comm_efficiency=round(best.comm_efficiency, 3),
    )
    if args.stage_capacities:
        ranges = partition_layers(ps.layers, len(caps), stage_capacities=caps)
        out["capacity_layer_split"] = [b - a for a, b in ranges]
    print(json.dumps(out, indent=2))
    return 0
