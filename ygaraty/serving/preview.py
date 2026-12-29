"""Read-only resource planning for the CLI and the interactive run menu."""

import json
import shutil
from pathlib import Path
from typing import NamedTuple

from ygaraty.backends.native.native_build import detect_backend
from . import diagnostics, models_cache
from ygaraty.backends.webgpu import catalog
from ygaraty.checkpoints import source
from .model_registry import load


def _available(path):
    path = path.resolve()
    while not path.exists() and path.parent != path:
        path = path.parent
    return shutil.disk_usage(path).free


def _local_size(layout):
    return sum(path.stat().st_size for path in layout.shards)


def _identity(name, quant):
    ref = source.parse_model_ref(name, quant)
    records = load().models
    if ref.kind == "registry":
        alias = ref.target.lower()
        record = records.get("qwen4-35b-a3b" if alias == "qwen4" else alias)
        if not record or not record.hf:
            raise catalog.unknown_model(name)
        return record, record.hf.repo, quant or record.hf.quant, None
    if ref.kind == "hf_repo":
        record = next(
            (r for r in records.values() if r.hf and r.hf.repo == ref.target),
            None,
        )
        return record, ref.target, ref.quant, None
    return (
        None,
        None,
        quant,
        source.discover_local_gguf(Path(ref.target), ref.quant),
    )


def _legacy_qwen4():
    from ygaraty.backends.native.qwen4_launch import REVISION, SHARD

    return (
        Path.home() / ".cache/ygaraty/models/qwen4-35b-a3b" / REVISION / SHARD
    )


def _weights(args, name):
    """Resolve local weights and look up registered sizes offline."""
    checkpoint = getattr(args, "checkpoint", None)
    quant = getattr(args, "quant", None)
    gguf = getattr(args, "gguf", "model.gguf")
    qwen4 = name.lower() in ("qwen4", "qwen4-35b-a3b")
    if checkpoint or (qwen4 and gguf != "model.gguf"):
        root = checkpoint or Path(gguf)
        if not root.exists():
            raise ValueError(f"Checkpoint does not exist: {root}")
        if (root / "model.bin").is_file():
            return None, None, None, 0
        path = (
            root / gguf if root.is_dir() and (root / gguf).is_file() else root
        )
        layout = source.discover_local_gguf(path, quant)
        return None, layout, layout.quant, 0
    record, repo, quant, layout = _identity(name, quant)
    if qwen4 and (not quant or quant.upper() == "Q4_K_M") and _legacy_qwen4().is_file():
        layout = source.discover_local_gguf(_legacy_qwen4())
    if repo and not layout:
        layout = source.cached_layout(repo, quant)
    if layout:
        quant = layout.quant or quant
    if record and record.hf.quant != quant:
        record = None  # The registered size only describes the default quant.
    size = record.hf.download_bytes if record else None
    return record, layout, quant, 0 if layout else size


def _bundle(path, context, slots):
    from ygaraty.backends.webgpu.configuration import json_object
    from .memory import estimate_memory

    data = json_object(path.read_bytes())
    count = len(data.get("stages") or [])
    if not count:
        raise ValueError("Bundle has no stages")
    try:
        reports = estimate_memory(data, context, slots)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("Invalid bundle stage metadata") from error
    return (
        [row["recommended"] for row in reports],
        reports[0]["context"],
        sum(row["weights"] for row in reports),
    )


def plan(args):
    from .cli import default_workspace

    serve = args.command == "serve"
    name = args.model_id if serve else args.model
    workers = args.workers if serve else args.contributors
    if not name or not name.strip():
        raise ValueError("--model is required")
    if workers is None and not (serve and args.bundle):
        raise ValueError("--num-workers is required")
    if workers is not None and not 1 <= workers <= 26:
        raise ValueError("--num-workers must be between 1 and 26")
    if not 1 <= args.port <= 65535 or not 1 <= args.slots <= 16:
        raise ValueError("Require port 1–65535 and slots 1–16")
    if args.context is not None and args.context < 1:
        raise ValueError("--context must be positive")
    if args.memory_gb is not None and args.memory_gb < 1:
        raise ValueError("--memory-gb must be positive")

    ram = diagnostics._system_ram_gib()
    layout = record = size = quant = download = per_worker = total = None
    context = args.context
    bounds = None
    name_for_workspace = name
    backend = detect_backend(getattr(args, "backend", "auto"))
    notes = []
    qwen4 = False
    if args.bundle:
        per_worker, context, size = _bundle(args.bundle, context, args.slots)
        if workers is not None and workers != len(per_worker):
            raise ValueError("--num-workers must match the bundle stage count")
        workers = len(per_worker)
        total = sum(per_worker)
        download, origin = 0, "local bundle"
    elif args.bundle_url:
        origin = "remote bundle"
        notes.append("Remote bundle metadata is unavailable offline.")
    else:
        record, layout, quant, download = _weights(args, name)
        origin = "Hugging Face"
        if layout:
            size = _local_size(layout)
            origin = "local or cached GGUF"
        elif download == 0:
            origin = "local checkpoint"
        else:
            size = download
        qwen4 = (
            name.lower() in ("qwen4", "qwen4-35b-a3b")
            or (layout and layout.family == "qwen4")
            or (record and record.family == "qwen4")
        )
        context = context or (32768 if qwen4 else 4096)
        if qwen4 and (
            workers > 2
            or args.slots not in (1, 2, 4)
            or not 2048 <= context <= 131072
        ):
            raise ValueError(
                "Qwen4 needs 1–2 workers, 1/2/4 slots and 2048–131072 tokens"
            )
        splits = getattr(args, "splits", None)
        if splits and not (qwen4 and splits == "auto"):
            try:
                bounds = [int(value) for value in splits.split(",")]
            except ValueError:
                raise ValueError(
                    "Use comma-separated layer boundaries for --splits"
                ) from None
            if (
                len(bounds) != workers + 1
                or bounds[0] != 0
                or any(b <= a for a, b in zip(bounds, bounds[1:]))
                or (record and bounds[-1] != record.layers)
            ):
                raise ValueError(
                    "--splits must cover all layers, one interval per worker"
                )
        if record:
            total = catalog.estimate(record, ram, context, args.slots)[
                "estimated_ram_bytes"
            ]
            if workers > record.layers:
                raise ValueError(
                    "Worker count cannot exceed model layer count"
                )
        if not total and size:
            total = size + max(512 << 20, size // 10)
            notes.append("RAM excludes unknown model state and KV cache.")
        if total and workers == 1:
            per_worker = [total]
        if workers > 1 and record and splits != "auto" and total:
            if not bounds:
                bounds = (
                    list(record.splits)
                    if len(record.splits) == workers + 1
                    else [
                        i * record.layers // workers
                        for i in range(workers + 1)
                    ]
                )
            # Keep the runtime allowance on each worker. Layer counts are
            # only a proxy for the distribution of embeddings and experts.
            weights = record.hf.download_bytes
            reserve = max(512 << 20, weights // 10)
            per_worker = [
                reserve + (total - reserve) * (end - start) // record.layers
                for start, end in zip(bounds, bounds[1:])
            ]
            notes.append(
                "Worker RAM assumes size scales with layer count."
            )
        elif workers > 1:
            notes.append(
                "Per-worker RAM depends on placement and is unknown offline."
            )
        if not size:
            notes.append(
                "No registered GGUF size for this source or quantization."
            )
        if record and record.hf.metadata_repo:
            notes.append(
                "Missing config and tokenizer files may also download."
            )
        if qwen4 and not serve:
            name_for_workspace = "qwen4"
        else:
            name_for_workspace = (
                record.model_id
                if record
                else layout.gguf.stem
                if layout
                else name
            )
    workspace = args.workspace or default_workspace(
        name if serve else name_for_workspace,
        workers,
        prepare=not (
            args.bundle or args.bundle_url or name_for_workspace == "qwen4"
        ),
    )
    if not (serve or args.workspace or args.bundle or args.bundle_url or qwen4):
        from .managed import generation_workspace

        workspace = generation_workspace(args, workspace)
    free = _available(source.hf_cache_root() if download != 0 else workspace)
    from .storage import preparation_bytes, check_space

    extra = 0
    if size and not (qwen4 or args.bundle or args.bundle_url):
        extra = preparation_bytes(size, workspace)
    required = download + extra if download is not None else None
    if download and download > free:
        notes.append("Insufficient free space for the weight download.")
    else:
        try:
            check_space((source.hf_cache_root(), download), (workspace, extra))
        except ValueError as error:
            notes.append(str(error))
    if per_worker and ram and max(per_worker) > ram * 2**30:
        notes.append(
            "Estimated worker RAM exceeds this computer's physical RAM."
        )
    if (
        args.memory_gb
        and per_worker
        and max(per_worker) > args.memory_gb * 2**30
    ):
        notes.append("Estimated worker RAM exceeds --memory-gb.")
    return dict(
        dry_run=True,
        model=name,
        source=origin,
        quant=quant,
        workers=workers,
        layer_boundaries=bounds,
        backend=backend,
        context=context,
        slots=args.slots,
        system_ram_gib=ram,
        estimated_ram_bytes=total,
        worker_ram_bytes=per_worker,
        weights_bytes=size,
        download_bytes=download,
        free_disk_bytes=free,
        additional_disk_bytes=required,
        workspace=str(workspace.resolve()),
        notes=notes,
    )


def preview(args):
    data = plan(args)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    def size(value, unit="GiB"):
        return catalog._size(value, unit) if value is not None else "unknown"

    print(f"Preview · {data['model']} · {data['quant'] or data['source']}")
    workers = data["workers"]
    slots = data["slots"]
    print(
        f"  Local backend   {data['backend']} · {workers} worker"
        + ("s" if workers != 1 else "")
    )
    context = data["context"] or "unknown"
    print(
        f"  Context         {context} tokens · {slots} slot"
        + ("s" if slots != 1 else "")
    )
    label = (
        "Total RAM" if data["source"] == "local bundle" else "One-worker RAM"
    )
    print(f"  {label:<16}{size(data['estimated_ram_bytes'])} estimated")
    if data["system_ram_gib"]:
        print(f"  Local RAM       {data['system_ram_gib']:.1f} GiB installed")
    if data["worker_ram_bytes"] and data["workers"] > 1:
        print(
            "  Per worker      "
            + ", ".join(map(size, data["worker_ram_bytes"]))
        )
    print(
        f"  Weights         {size(data['weights_bytes'], 'GB')}"
        f" · {data['source']}"
    )
    unit = "" if "bundle" in data["source"] else " · GGUF only"
    print(f"  Download        {size(data['download_bytes'], 'GB')}{unit}")
    print(f"  Extra disk      {size(data['additional_disk_bytes'])} estimated incl. preparation")
    print(f"  Free disk       {size(data['free_disk_bytes'])}")
    print(f"  Workspace       {data['workspace']}")
    for note in data["notes"]:
        print(f"  {note}")
    print("Preview only. Nothing was downloaded, prepared or started.")
    return 0


class ModelChoice(NamedTuple):
    name: str
    quant: str | None
    size: str
    fit: str
    layout: source.LocalModelLayout | None
    download: int | None


def pick_model(args):
    """Prompt only when both stdin and stdout are terminals."""
    ram = diagnostics._system_ram_gib()
    rows = catalog.catalog()
    available = _available(source.hf_cache_root())
    choices, shown = [], set()
    print(
        f"Choose a model · {detect_backend(args.backend)} · "
        + (f"{ram:.1f} GiB RAM" if ram else "RAM unknown")
    )
    print("     Model              Quant      Weights      RAM fit    Source")
    entries = []
    for row in rows:
        name = row["model"]
        record, layout, quant, download = _weights(args, name)
        if layout:
            shown.add(layout.gguf.resolve())
        fit = (
            catalog.estimate(record, ram, args.context, args.slots)["ram_fit"]
            if record
            else "unknown"
        )
        size = catalog._size(_local_size(layout) if layout else download, "GB")
        entries.append(ModelChoice(name, quant, size, fit, layout, download))
    best = max(
        (
            e
            for e in entries
            if e.fit == "fits" and (e.layout or (e.download or 0) <= available)
        ),
        key=lambda e: load().models[e.name].hf.download_bytes or 0,
        default=None,
    )
    for entry in entries:
        name, quant, size, fit, layout, download = entry
        suggested = " · suggested" if entry is best else ""
        if download and download > available:
            suggested = " · low disk"
        choices.append(name)
        print(
            f" {len(choices):2}  {name:18} {(quant or '?'):9} "
            f"{size:>9}   {fit:9}  "
            f"{'cached' if layout else 'download'}{suggested}"
        )
    for _, _, _, _, groups in models_cache.cached_groups():
        for label, first, shards in groups:
            if first.resolve() in shown:
                continue
            shown.add(first.resolve())
            choices.append(str(first))
            size = catalog._size(sum(p.stat().st_size for p in shards), "GB")
            print(
                f" {len(choices):2}  {label} · {size} · cached · RAM unknown"
            )
    print("RAM fit assumes one worker. Use --dry-run for a full preview.")
    while True:
        try:
            answer = input("Model number or name (q to cancel) › ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if answer.lower() in {"q", "quit", "exit"}:
            return None
        if answer in choices:
            return answer
        if answer.isascii() and answer.isdecimal() and len(answer) < 9:
            index = int(answer)
            if 1 <= index <= len(choices):
                return choices[index - 1]
        print(f"Choose a number from 1 to {len(choices)} or a listed name.")
