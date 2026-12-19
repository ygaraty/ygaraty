"""Model aliases and their Hugging Face sources, from models.toml."""

import json
import sys

from .model_registry import load as load_registry


def catalog(include_experimental=False):
    rows = []
    for name, record in load_registry().models.items():
        hf = record.hf
        if hf is None and not include_experimental:
            continue
        rows.append(dict(
            model=name, family=record.family, layers=record.layers,
            support="supported" if hf else "experimental",
            hf_repo=hf.repo if hf else None,
            hf_quant=hf.quant if hf else None,
            mmproj=hf.mmproj if hf else None,
            modalities=list(record.modalities),
            default_splits=list(record.splits),
            validation=record.validation, evidence=record.evidence,
        ))
    return rows


def estimate(record, ram, context=None, slots=1):
    """Single worker planning estimate, independent of free GPU memory."""
    hf = record.hf
    context = context or (32768 if record.family == "qwen4" else 4096)
    size = hf.download_bytes if hf else None
    state = required = None
    fit = "unknown"
    if size and hf.state_16k_kib:
        # Linear approximation. Recurrent state and scratch vary by backend.
        state = (hf.state_16k_kib * 1024 * context * slots + 16383) // 16384
        reserve = max(512 << 20, size // 10)
        required = max(record.memory_gb << 30, size + reserve) + state
        if ram:
            fraction = required / (ram * (1 << 30))
            fit = "fits" if fraction <= 0.75 else "tight" if fraction <= 1 else "over"
    return dict(download_bytes=size, context=context, slots=slots,
                state_bytes=state, estimated_ram_bytes=required,
                system_ram_gib=ram, ram_fit=fit)


def recommendations(rows, ram):
    """Prefer the largest supported default that leaves 25% of RAM free."""
    records = load_registry().models
    for row in rows:
        row.update(estimate(records[row["model"]], ram))
    candidates = [row for row in rows if row["ram_fit"] == "fits"]
    best = max(candidates, key=lambda row: row["download_bytes"], default=None)
    for row in rows:
        row["recommended_by_ram"] = row is best
    return best


def _size(value, unit):
    if value is None:
        return "?"
    return f"{value / (1e9 if unit == 'GB' else 2**30):.2f} {unit}"


def show(include_experimental=False, as_json=False, out=None):
    from .diagnostics import _system_ram_gib
    from ..native.native_build import detect_backend

    out = out or sys.stdout
    rows = catalog(include_experimental)
    ram = _system_ram_gib()
    best = recommendations(rows, ram)
    if as_json:
        print(json.dumps(rows, indent=2), file=out)
        return 0
    memory = f"{ram:.1f} GiB RAM" if ram else "RAM unknown"
    print(f"Models from Hugging Face · {detect_backend()} · {memory}\n", file=out)
    table = [("MODEL", "QUANT", "MODALITIES", "DOWNLOAD", "EST. RAM", "RAM FIT")]
    for row in rows:
        name = row["model"]
        if row["support"] == "experimental":
            name += " (experimental)"
        mods = "+".join(row.get("modalities") or ("text",))
        table.append((name, row["hf_quant"] or "local", mods,
                      _size(row["download_bytes"], "GB"),
                      _size(row["estimated_ram_bytes"], "GiB"), row["ram_fit"]))
    widths = [max(map(len, col)) for col in zip(*table)]
    for name, quant, mods, size, memory, fit in table:
        print(f"  {name:<{widths[0]}}  {quant:<{widths[1]}}  {mods:<{widths[2]}}  "
              f"{size:>{widths[3]}}  {memory:>{widths[4]}}  {fit}", file=out)
    print("\nOne worker at default context. GPU memory and free RAM may vary.", file=out)
    if best:
        print(f"Suggested by RAM: ygaraty run {best['model']}", file=out)
    elif ram:
        print("No model leaves 25% RAM free. Consider sharing across workers.", file=out)
    else:
        print("Check memory and GPU support with ygaraty doctor.", file=out)
    print("\nDetails: ygaraty models info MODEL   Cached: ygaraty ls", file=out)
    print("Share:   ygaraty launch --model qwen3.5-0.8b --workers 2 --lan", file=out)
    return 0


def unknown_model(name):
    from ygaraty.cli import suggestion

    hint = suggestion(name, [row["model"] for row in catalog()])
    return ValueError(
        f"Unknown or unsupported model {name!r}.{hint} Run 'ygaraty models' to list names."
    )


def model_info(name, context=None, slots=1, opener=None):
    """Describe the HF source without downloading model weights."""
    record = load_registry().models.get(name)
    if record is None or record.hf is None:
        raise unknown_model(name)
    if context is not None and context < 1:
        raise ValueError("Context must be positive")
    if not 1 <= slots <= 16:
        raise ValueError("Slots must be between 1 and 16")
    if record.family == "qwen4" and (
        slots not in (1, 2, 4) or context is not None and not 2048 <= context <= 131072
    ):
        raise ValueError("Qwen4 needs 2048–131072 context tokens and 1, 2 or 4 slots")
    from .diagnostics import _system_ram_gib

    return dict(model=name, family=record.family, layers=record.layers,
                **estimate(record, _system_ram_gib(), context, slots),
                hf_repo=record.hf.repo, hf_quant=record.hf.quant,
                mmproj=record.hf.mmproj, modalities=list(record.modalities),
                validation=record.validation, evidence=record.evidence,
                configurations=[])


def show_info(args, out=None, opener=None):
    out = out or sys.stdout
    info = model_info(args.name, args.context, args.slots, opener)
    if args.json:
        print(json.dumps(info, indent=2), file=out)
        return 0
    print(f"{info['model']} ({info['family']}, {info['layers']} layers)", file=out)
    quant = f":{info['hf_quant']}" if info['hf_quant'] else ""
    print(f"  Hugging Face GGUF: {info['hf_repo']}{quant}", file=out)
    mods = ", ".join(info.get("modalities") or ("text",))
    if info.get("mmproj"):
        mods += f" ({info['mmproj']})"
    print(f"  Modalities: {mods}", file=out)
    print(f"  {info['validation']}", file=out)
    print(f"  GGUF download: {_size(info['download_bytes'], 'GB')}", file=out)
    print(f"  One worker · {info['context']:,} tokens · {info['slots']} slot(s)", file=out)
    print(f"  Estimated RAM: {_size(info['estimated_ram_bytes'], 'GiB')} "
          f"({info['ram_fit']}) · includes {_size(info['state_bytes'], 'GiB')} state", file=out)
    print("  RAM estimate only. Check available GPU memory before launching.", file=out)
    flags = f" --context {args.context}" if args.context else ""
    if args.slots != 1:
        flags += f" --slots {args.slots}"
    if info["ram_fit"] == "over":
        print("\nAbove system RAM. Consider a smaller model or multiple workers.", file=out)
    else:
        print(f"\nStart locally: ygaraty run {info['model']}{flags} --open-chat", file=out)
    return 0


def add_parser(commands):
    models = commands.add_parser("models", help="Show download sizes and estimated RAM for one worker")
    operations = models.add_subparsers(dest="operation")
    calc = operations.add_parser("fit", help="Calculate one-worker RAM and disk budgets")
    calc.add_argument("--ram", type=float, required=True, help="System RAM in GiB")
    calc.add_argument("--disk", type=float, help="Free disk in GiB")
    calc.add_argument("--context", type=int)
    calc.add_argument("--slots", type=int, default=1)
    calc.add_argument("--json", action="store_true")
    listing = operations.add_parser("list", help="List supported models")
    info = operations.add_parser("info", help="Show model source, validation and estimated RAM for a context and slot count")
    info.add_argument("name", help="A model from 'ygaraty models'")
    info.add_argument("--context", type=int, help="Requested context tokens")
    info.add_argument("--slots", type=int, default=1, help="Chats at a time, 1–16")
    info.add_argument("--json", action="store_true", help="Machine-readable output")
    info.add_argument("--remote", action="append", metavar="NAME",
                      help="Inspect a worker. Repeat to compare split placement")
    for parser in (models, listing):
        parser.add_argument("--available", action="store_true", help="List cached models (local unless --remote is given)")
        parser.add_argument("--fits", metavar="NAME", help="List estimated fits for a worker or local")
        parser.add_argument("--remote", action="append", metavar="NAME", help="Inspect worker caches and memory")
        parser.add_argument("--context", type=int)
        parser.add_argument("--slots", type=int, default=1)
        parser.add_argument("--all", action="store_true", help="Include experimental models")
        parser.add_argument("--json", action="store_true", help="Machine-readable output")


def run(args):
    if getattr(args, "remote", None) or getattr(args, "available", False) or getattr(args, "fits", None):
        from .selection import show_selection

        return show_selection(args)
    if args.operation in (None, "list") and (args.context is not None or args.slots != 1):
        raise ValueError("Use --fits local, --remote NAME or --available with context or slots")
    if getattr(args, "operation", None) == "info":
        return show_info(args)
    if args.operation == "fit":
        return calculate(args)
    return show(args.all, args.json)


def calculate(args):
    """Use the same per-worker estimate as models info, with a cold disk budget."""
    import math
    from .storage import fresh_bundle_bytes

    if not math.isfinite(args.ram) or args.ram <= 0 or (
        args.disk is not None and (not math.isfinite(args.disk) or args.disk <= 0)
    ):
        raise ValueError("RAM and free disk must be positive GiB values")
    if not 1 <= args.slots <= 16 or (args.context is not None and args.context < 1):
        raise ValueError("Use a positive context and 1–16 slots")
    rows = []
    for record in load_registry().models.values():
        if not record.hf or not record.hf.download_bytes:
            continue
        q4 = record.family == "qwen4"
        if q4 and (args.slots not in (1, 2, 4) or not 2048 <= (args.context or 32768) <= 131072):
            continue
        data = estimate(record, args.ram, args.context, args.slots)
        size = data["download_bytes"]
        disk = size + (0 if q4 else fresh_bundle_bytes(size))
        fit = "low disk" if args.disk is not None and disk > args.disk * 2**30 else data["ram_fit"]
        rows.append(dict(model=record.model_id, quant=record.hf.quant, **data,
                         cold_disk_bytes=disk, result=fit))
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print("  MODEL              CONTEXT      RAM       DISK    ESTIMATE")
        for r in rows:
            print(f"  {r['model']:<18} {r['context']:>7,}  {r['estimated_ram_bytes']/2**30:>6.2f} GiB"
                  f"  {r['cold_disk_bytes']/2**30:>6.2f} GiB  {r['result']}")
        print("One worker, cold cache. Check GPU limits separately.")
    return 0


def auto_quant(model, memory_gb=None, *, offline=False, folder=None, context=None, slots=1, registry_only=False, worker_cache=()):
    """Prefer a complete local quant, then an online candidate fitting RAM."""
    from pathlib import Path
    from .checkpoints import source
    from .diagnostics import _system_ram_gib

    if not model:
        raise ValueError("Select a model for --quant auto")
    ref = source.parse_model_ref(model)
    if ref.quant:
        return ref.quant
    records = load_registry().models
    alias = "qwen4-35b-a3b" if model.lower() == "qwen4" else model.lower()
    record = records.get(alias)
    if ref.kind == "hf_repo":
        record = next((r for r in records.values() if r.hf and r.hf.repo == ref.target), None)
    repo = record.hf.repo if record and record.hf else ref.target if ref.kind == "hf_repo" else None
    ram = _system_ram_gib()
    limit = memory_gb or (ram * .75 if ram else None)
    if ref.kind == "local_file":
        return source._extract_quant(Path(ref.target).name)
    if folder or ref.kind == "local_dir":
        roots = [Path(folder or ref.target)]
    elif repo:
        roots = [*source.standard_hf_hub_dirs(repo),
                 source.hf_cache_root() / repo.replace("/", "--")]
    else:
        raise unknown_model(model)
    state = estimate(record, ram, context, slots)["state_bytes"] if record and record.hf else 0

    def fits(size):
        required = size + max(512 << 20, size // 10) + (state or 0)
        return not limit or required <= limit * 2**30

    if registry_only and repo:
        cached = [
            (size, quant)
            for item in worker_cache if item["name"].lower() == repo.lower()
            for quant, size in item.get("quant_bytes", {}).items()
            if size > 0 and fits(size)
        ]
        if cached:
            return max(cached)[1]

    def choose(candidates, sizes):
        choices = []
        for label, first, paths in candidates:
            quant = source._extract_quant(f"{first.parent.name}/{label}")
            size = sum(sizes.get(p, 0) for p in paths)
            if not quant or not size:
                continue
            if not fits(size):
                continue
            choices.append((size, quant))
        return max(choices)[1] if choices else None

    for root in ([] if registry_only else roots):
        files = [p for p in [*root.glob("*.gguf"), *root.glob("*/*.gguf")] if p.is_file()]
        choice = choose(source._group_gguf_paths(files), {p:p.stat().st_size for p in files})
        if choice:
            return choice
    if repo and not folder and not offline:
        sizes = {}
        names = source._list_hf_ggufs(repo, revision=ref.revision, sizes=sizes)
        paths = [Path(name) for name in names]
        choice = choose(source._group_gguf_paths(paths), {p:sizes.get(str(p), 0) for p in paths})
        if choice:
            return choice
    if record and record.hf and offline and not folder:
        size = estimate(record, ram, context, slots)["estimated_ram_bytes"]
        if size and (not limit or size <= limit * 2**30):
            return record.hf.quant
    raise ValueError("No matching quant fits the estimated budget. Use --memory-gb or choose --quant explicitly.")
