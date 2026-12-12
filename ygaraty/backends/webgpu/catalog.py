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
    table = [("MODEL", "QUANT", "DOWNLOAD", "EST. RAM", "RAM FIT")]
    for row in rows:
        name = row["model"]
        if row["support"] == "experimental":
            name += " (experimental)"
        table.append((name, row["hf_quant"] or "local",
                      _size(row["download_bytes"], "GB"),
                      _size(row["estimated_ram_bytes"], "GiB"), row["ram_fit"]))
    widths = [max(map(len, col)) for col in zip(*table)]
    for name, quant, size, memory, fit in table:
        print(f"  {name:<{widths[0]}}  {quant:<{widths[1]}}  "
              f"{size:>{widths[2]}}  {memory:>{widths[3]}}  {fit}", file=out)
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
    listing = operations.add_parser("list", help="List supported models")
    info = operations.add_parser("info", help="Show model source, validation and estimated RAM for a context and slot count")
    info.add_argument("name", help="A model from 'ygaraty models'")
    info.add_argument("--context", type=int, help="Requested context tokens")
    info.add_argument("--slots", type=int, default=1, help="Chats at a time, 1–16")
    info.add_argument("--json", action="store_true", help="Machine-readable output")
    for parser in (models, listing):
        parser.add_argument("--all", action="store_true", help="Include experimental models")
        parser.add_argument("--json", action="store_true", help="Machine-readable output")


def run(args):
    if getattr(args, "operation", None) == "info":
        return show_info(args)
    return show(args.all, args.json)
