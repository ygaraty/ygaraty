"""CLI entrypoint for `ygaraty bench` (kernel profiler, vision profiler, compare, and model bench)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .fixtures import list_fixtures
from .harness import (
    compare_reports,
    format_compare_markdown,
    format_compare_table,
    format_markdown,
    format_table,
    run_kernel_suite,
    run_vision_suite,
    save_report,
)

BENCH_SUBCOMMANDS = frozenset({"list", "kernels", "vision", "compare"})


def _resolve_mmproj_arg(target: str | None) -> Path:
    """Resolve an explicit mmproj-*.gguf path, directory, or cached model alias."""
    from ygaraty.backends.webgpu.checkpoints.source import find_mmproj_gguf

    if target:
        p = Path(target).expanduser()
        if p.is_file():
            return p.resolve()
        if p.is_dir():
            found = find_mmproj_gguf(p)
            if found is not None:
                return found
        # Try HF cache folder for a registered model alias (e.g. qwen3.5-0.8b, qwen3.5-4b)
        from ygaraty.backends.webgpu.model_registry import load as load_registry

        reg = load_registry()
        rec = reg.models.get(target)
        if rec and rec.hf:
            cache_root = Path.home() / ".cache" / "ygaraty" / "hf" / rec.hf.repo.replace("/", "--")
            found = find_mmproj_gguf(cache_root)
            if found is not None:
                return found
        raise ValueError(f"Could not find an mmproj-*.gguf file for {target!r}")

    # Auto-discover any cached mmproj-*.gguf in ~/.cache/ygaraty/hf
    hf_root = Path.home() / ".cache" / "ygaraty" / "hf"
    if hf_root.is_dir():
        for folder in sorted(hf_root.iterdir()):
            if folder.is_dir():
                found = find_mmproj_gguf(folder)
                if found is not None:
                    return found
    raise ValueError(
        "No cached mmproj-*.gguf found. Pass a path to mmproj-BF16.gguf or a cached model alias (e.g. qwen3.5-0.8b)."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ygaraty bench",
        description="Kernel profiler and reproducible benchmark harness (or `ygaraty bench MODEL` for local decode).",
    )
    sub = p.add_subparsers(dest="subcommand")

    ls = sub.add_parser("list", help="List registered benchmark fixtures and kernels")
    ls.add_argument("--suite", choices=("kernels", "vision"), help="Filter by suite")
    ls.add_argument("--json", action="store_true", help="Output as JSON")

    kern = sub.add_parser("kernels", help="Run deterministic GPU kernel microbenchmarks")
    kern.add_argument("--fixture", action="append", dest="fixtures", help="Fixture name (repeatable)")
    kern.add_argument("--kernel", dest="kernel_id", help="Filter by kernel ID (e.g. vision_bidir_attn)")
    kern.add_argument("--tag", help="Filter by tag (e.g. decode, vision, bandwidth, attention)")
    kern.add_argument("--warmup", type=int, default=5, help="Warmup iterations (default: 5)")
    kern.add_argument("--iters", type=int, default=20, help="Timed iterations (default: 20)")
    kern.add_argument("--json", action="store_true", help="Output JSON report")
    kern.add_argument("--markdown", action="store_true", help="Output Markdown table")
    kern.add_argument("--out", type=Path, help="Save JSON report to FILE")

    vis = sub.add_parser("vision", help="Benchmark and per-kernel profile NativeMetalVisionEncoder")
    vis.add_argument("target", nargs="?", help="Path to mmproj-*.gguf, directory, or cached model alias")
    vis.add_argument("--fixture", action="append", dest="fixtures", help="Vision fixture (e.g. vision_128x128)")
    vis.add_argument("--warmup", type=int, default=1, help="Warmup iterations (default: 1)")
    vis.add_argument("--iters", type=int, default=3, help="Timed iterations (default: 3)")
    vis.add_argument("--json", action="store_true", help="Output JSON report")
    vis.add_argument("--markdown", action="store_true", help="Output Markdown report")
    vis.add_argument("--out", type=Path, help="Save JSON report to FILE")

    cmp_p = sub.add_parser("compare", help="Compare two saved benchmark JSON reports")
    cmp_p.add_argument("baseline", type=Path, help="Baseline JSON report")
    cmp_p.add_argument("candidate", type=Path, help="Candidate JSON report")
    cmp_p.add_argument("--json", action="store_true", help="Output JSON diff")
    cmp_p.add_argument("--markdown", action="store_true", help="Output Markdown table")

    return p


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not args_list or args_list in (["-h"], ["--help"]):
        parser.print_help()
        print("\nModel decode benchmark (legacy): ygaraty bench MODEL [--steps 30] [--context 4096] [--json]")
        return 0

    args = parser.parse_args(args_list)

    if args.subcommand == "list":
        fxs = list_fixtures(suite=args.suite)
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "name": f.name,
                            "suite": f.suite,
                            "kernel_id": f.kernel_id,
                            "tags": list(f.tags),
                            "description": f.description,
                        }
                        for f in fxs
                    ],
                    indent=2,
                )
            )
            return 0
        cols = [("FIXTURE", "SUITE", "KERNEL", "TAGS", "DESCRIPTION")]
        for f in fxs:
            cols.append((f.name, f.suite, f.kernel_id, ",".join(f.tags), f.description))
        widths = [max(len(r[i]) for r in cols) for i in range(4)]
        for i, r in enumerate(cols):
            print(f"  {r[0]:<{widths[0]}}  {r[1]:<{widths[1]}}  {r[2]:<{widths[2]}}  {r[3]:<{widths[3]}}  {r[4]}")
            if i == 0:
                print("  " + "  ".join("-" * w for w in widths) + "  " + "-" * 11)
        return 0

    if args.subcommand == "kernels":
        report = run_kernel_suite(
            fixtures=args.fixtures,
            kernel_id=args.kernel_id,
            tag=args.tag,
            warmup=args.warmup,
            iters=args.iters,
        )
        if args.out:
            save_report(report, args.out)
        if args.json:
            print(json.dumps(report, indent=2))
        elif args.markdown:
            print(format_markdown(report))
        else:
            print(format_table(report))
        return 0

    if args.subcommand == "vision":
        mmproj = _resolve_mmproj_arg(args.target)
        report = run_vision_suite(
            mmproj,
            fixtures=args.fixtures,
            warmup=args.warmup,
            iters=args.iters,
        )
        if args.out:
            save_report(report, args.out)
        if args.json:
            print(json.dumps(report, indent=2))
        elif args.markdown:
            print(format_markdown(report))
        else:
            print(format_table(report))
        return 0

    if args.subcommand == "compare":
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        cand = json.loads(args.candidate.read_text(encoding="utf-8"))
        diff = compare_reports(base, cand)
        if args.json:
            print(json.dumps(diff, indent=2))
        elif args.markdown:
            print(format_compare_markdown(diff))
        else:
            print(format_compare_table(diff))
        return 0

    parser.print_help()
    return 2
