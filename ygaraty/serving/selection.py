"""Read-only, registry-based placement comparisons for the models command."""

import json
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from . import diagnostics, remote_peer, remotes, split_run
from ygaraty.backends.webgpu import catalog
from .storage import fresh_bundle_bytes

GIB = 1 << 30


def inspect_worker(name, specs):
    if name != "local":
        try:
            return remotes.probe(remotes.lookup(name), catalog=specs)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    report = diagnostics.collect_doctor_report()
    from ygaraty.checkpoints.source import hf_cache_root

    _, free, shared, shared_free = remote_peer.gpu_memory(report)
    root = hf_cache_root()
    while root.parent != root and not root.exists():
        root = root.parent
    workspace = Path.cwd()
    return dict(
        model_files=remote_peer.model_files(specs),
        ram_gib=report.get("ram_gib"),
        available_gib=free,
        available_ram_gib=report.get("available_ram_gib"),
        shared_gib=shared,
        shared_free_gib=shared_free,
        free_bytes=shutil.disk_usage(workspace).free,
        cache_free_bytes=shutil.disk_usage(root).free,
        shared_disk=root.stat().st_dev == workspace.stat().st_dev,
        backend=report["recommended_backend"],
        vision=True,
        offline_cache=remote_peer.offline_cache(),
    )


def single(record, name, report, context, slots):
    hf = record.hf
    files = dict(report["model_files"][record.model_id])
    if record.family == "qwen4" and report.get("compact_qwen4"):
        files.update(
            remaining_bytes=0,
            missing_shards=[],
            quants=sorted(set(files["quants"]) | {"IQ2_S"}),
        )
    estimate = catalog.estimate(record, report.get("ram_gib"), context, slots)
    required = estimate["estimated_ram_bytes"]
    if record.family == "qwen4":
        # The second shard's n-gram table stays disk-backed.
        required = record.memory_gb * GIB + estimate["state_bytes"]
    available = report.get("available_gib")
    if report.get("shared_gib") and report.get("shared_free_gib") is not None:
        available = max(available or 0, report["shared_free_gib"])
        if report.get("available_ram_gib") is not None:
            available = min(available, report["available_ram_gib"])
    if available is None:
        available = report.get("available_ram_gib")
    headroom = (
        int(available * GIB) - required if available is not None else None
    )
    fit = (
        "unknown" if headroom is None else "fits" if headroom >= 0 else "over"
    )
    remaining = files["remaining_bytes"]
    prepare = (
        0
        if record.family == "qwen4"
        else fresh_bundle_bytes(hf.download_bytes)
    )
    free = report.get("free_bytes")
    if report.get("native") is False and name != "local":
        fit = "runtime unavailable"
    if free is not None and (
        remaining + prepare > free
        if report.get("shared_disk", True)
        else remaining > report["cache_free_bytes"] or prepare > free
    ):
        fit = "low disk"
    vision = "text only"
    if hf.mmproj:
        vision = (
            "projector cached" if files["projector"] else "projector missing"
        )
        if report.get("vision") is False:
            vision += ", runtime update needed"
    return dict(
        worker=name,
        backend=report["backend"],
        **files,
        vision=vision,
        offline_cache=report.get("offline_cache"),
        estimated_ram_bytes=required,
        headroom_bytes=headroom,
        fit=fit,
    )


def split_plan(record, names, reports, singles, context, slots):
    from ygaraty.compiler.gguf_planner import (
        WorkerProfile,
        evaluate_stage,
        usable_memory,
    )

    if any("error" in r for r in reports):
        return dict(reason="A worker is unavailable")
    if (
        record.model_id not in split_run.MODELS
        or slots != 1
        or "local" in names
    ):
        return dict(
            reason="Managed SSH split unavailable for this model, slot count or worker set"
        )
    if context > (32768 if record.family == "qwen3moe" else 16384) or (
        record.family == "inkling2" and len(names) != 2
    ):
        return dict(reason="Unsupported split context or worker count")
    if any(
        not r.get("native") or r["backend"] not in ("metal", "vulkan")
        for r in reports
    ):
        return dict(
            reason="Split requires native Metal or Vulkan on each worker"
        )
    hf = record.hf
    model = dict(
        model=record.model_id,
        repo=hf.repo,
        family=record.family,
        layers=record.layers,
        context=context,
        size=hf.download_bytes,
        quant=hf.quant,
        workers=names,
        bounds=[0, 18, 24] if record.family == "inkling2" else None,
        preview=True,
    )
    try:
        budgets = [split_run.budget(r, None) for r in reports]
        for row in singles:
            if row["remaining_bytes"]:
                continue
            model["internal_cache"] = bool(row["offline_cache"])
            header = split_run.query(
                remotes.lookup(row["worker"]), "describe", model
            )
            if header:
                break
        else:
            return dict(
                reason=f"Cache {hf.quant} on a worker for a layer-by-layer estimate"
            )
        bounds = split_run.placement(header, model, budgets)
        profile = split_run.resident_profile(header, model)
        stages = []
        for i, limit in enumerate(budgets):
            first, last = bounds[i : i + 2]
            stage = evaluate_stage(
                profile, WorkerProfile(limit), i, first, last
            )
            stages.append(
                dict(
                    worker=names[i],
                    layers=[first, last],
                    headroom_bytes=usable_memory(limit)
                    - stage.estimated_gpu_bytes,
                )
            )
        return dict(stages=stages)
    except (ValueError, OSError) as exc:
        return dict(reason=str(exc))


def describe(record, names, reports, context, slots):
    context = context or (32768 if record.family == "qwen4" else 4096)
    rows = [
        dict(worker=name, fit="unavailable", error=report["error"], quants=[])
        if "error" in report
        else single(record, name, report, context, slots)
        for name, report in zip(names, reports)
    ]
    split = (
        split_plan(record, names, reports, rows, context, slots)
        if len(names) > 1
        else None
    )
    fits = [r for r in rows if r["fit"] == "fits"]
    if fits:
        best = min(
            fits, key=lambda r: (r["remaining_bytes"], -r["headroom_bytes"])
        )
        why = f"{best['worker']} alone · least download, then most free memory among fits"
    elif split and split.get("stages"):
        why = "Split · no single worker fits, but the stages fit their GPU budgets"
    else:
        why = "No confirmed fit · check memory, storage and context"
    return dict(
        model=record.model_id,
        quant=record.hf.quant,
        context=context,
        slots=slots,
        hf_repo=record.hf.repo,
        layers=record.layers,
        modalities=list(record.modalities),
        workers=rows,
        split=split,
        recommendation=why,
        validation=record.validation,
        evidence=record.evidence,
    )


def render(result, detailed):
    print(
        f"{result['model']} · {result['quant']} · {result['context']:,} context · {result['slots']} slot(s)"
    )
    for r in result["workers"]:
        if "error" in r:
            print("  " + r["error"])
            continue
        cache = ", ".join(r["quants"]) or "none"
        left = r["remaining_bytes"]
        head = r["headroom_bytes"]
        free = "unknown" if head is None else f"{head / GIB:+.2f} GiB"
        print(
            f"  {r['worker']} · {r['backend']} · {r['fit']} · {r['estimated_ram_bytes'] / GIB:.2f} GiB estimated · {free} headroom"
        )
        remaining = (
            f"{left / GIB:.2f} GiB"
            if left >= 10 << 20 or not left
            else f"{left:,} bytes"
        )
        print(
            f"    Cached {cache} · {remaining} weights remaining · {r['vision']}"
        )
        if r["offline_cache"]:
            print("    Configured cache offline")
        if r["missing_shards"]:
            print(
                "    Missing shards · "
                + ", ".join(ascii(n)[1:-1] for n in r["missing_shards"])
            )
    split = result["split"]
    if split:
        if "reason" in split:
            print("  Split · " + split["reason"])
        for stage in split.get("stages", []):
            start, end = stage["layers"]
            print(
                f"  Split · {stage['worker']} layers {start}–{end - 1} · {stage['headroom_bytes'] / GIB:+.2f} GiB estimated headroom"
            )
    if detailed:
        print("  Source · " + result["hf_repo"])
        print("  Recommendation · " + result["recommendation"])
        print(
            f"  Prior validation · {result['validation']} ({result['evidence']})"
        )


def show_selection(args):
    fits = getattr(args, "fits", None)
    if getattr(args, "all", False):
        raise ValueError(
            "Cache and fit reports cover registered GGUF models. Omit --all"
        )
    if fits and args.remote:
        raise ValueError("Choose --fits NAME or --remote NAME")
    names = args.remote or [fits or "local"]
    if len(set(names)) != len(names) or len(names) > 26:
        raise ValueError("Choose distinct workers (up to 26)")
    if (
        args.context is not None and args.context < 1
    ) or not 1 <= args.slots <= 16:
        raise ValueError("Use a positive context and 1–16 slots")
    detailed = args.operation == "info"
    records = catalog.load_registry().models
    if detailed:
        name = args.name.lower()
        name = "qwen4-35b-a3b" if name == "qwen4" else name
        catalog.model_info(name, args.context, args.slots)
        choices = [records[name]]
    else:
        choices = [
            r
            for r in records.values()
            if r.hf
            and r.hf.download_bytes
            and (
                r.family != "qwen4"
                or args.slots in (1, 2, 4)
                and 2048 <= (args.context or 32768) <= 131072
            )
        ]
    specs = [
        dict(
            name=r.model_id,
            repo=r.hf.repo,
            quant=r.hf.quant,
            size=r.hf.download_bytes,
        )
        for r in choices
    ]
    profiles = [remotes.lookup(n) for n in names if n != "local"]
    if len({(p["destination"], p.get("port")) for p in profiles}) != len(
        profiles
    ):
        raise ValueError("Choose distinct SSH destinations")
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks = [pool.submit(inspect_worker, name, specs) for name in names]
        reports = []
        for task in tasks:
            try:
                reports.append(task.result())
            except ValueError as exc:
                if len(names) == 1:
                    raise
                reports.append(dict(error=str(exc)))
    if all("error" in report for report in reports):
        raise ValueError("No requested workers are available")
    results = [
        describe(r, names, reports, args.context, args.slots) for r in choices
    ]
    if getattr(args, "available", False):
        results = [
            item
            for item in results
            if any(r["quants"] for r in item["workers"])
        ]
    if fits:
        results = [
            item for item in results if item["workers"][0]["fit"] == "fits"
        ]
        results.sort(
            key=lambda item: (
                item["workers"][0]["remaining_bytes"],
                -item["workers"][0]["headroom_bytes"],
            )
        )
    if args.json:
        print(json.dumps(results[0] if detailed else results, indent=2))
    elif not results:
        print("No matching models.")
    else:
        for item in results:
            render(item, detailed or len(names) > 1)
        print(
            "Estimates use default weights and text state. Vision needs additional memory and files."
        )
    return 0
