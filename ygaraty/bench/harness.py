"""Reproducible benchmark runner, report formatters, and before/after comparator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .fixtures import BenchFixture, get_fixture, list_fixtures
from .profiler import MetalKernelProfiler, collect_environment, profile_vision_mmproj


def run_kernel_suite(
    *,
    fixtures: list[str] | None = None,
    kernel_id: str | None = None,
    tag: str | None = None,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, Any]:
    """Run registered Metal kernel microbenchmarks and return a structured report."""
    selected: list[BenchFixture]
    if fixtures:
        selected = [get_fixture(name) for name in fixtures]
    else:
        selected = list_fixtures(suite="kernels", kernel_id=kernel_id)
    if tag:
        selected = [f for f in selected if tag in f.tags]
    if not selected:
        raise ValueError("No matching kernel benchmark fixtures selected")

    with MetalKernelProfiler() as prof:
        rows = [prof.run_fixture(fx, warmup=warmup, iters=iters) for fx in selected]
        env = collect_environment(gpu_name=prof.gpu_name)
    return {
        "schema": 1,
        "suite": "kernels",
        "warmup": warmup,
        "iters": iters,
        "environment": env,
        "results": rows,
    }


def run_vision_suite(
    mmproj_path: str | Path,
    *,
    fixtures: list[str] | None = None,
    warmup: int = 1,
    iters: int = 3,
) -> dict[str, Any]:
    """Run NativeMetalVisionEncoder stage benchmarks + per-kernel GPU profile."""
    selected = [get_fixture(name) for name in fixtures] if fixtures else list_fixtures(suite="vision")
    if not selected:
        raise ValueError("No matching vision benchmark fixtures selected")
    return profile_vision_mmproj(mmproj_path, selected, warmup=warmup, iters=iters)


def _metric_key(suite: str) -> str:
    return "batched_gpu_ms" if suite == "vision" else "median_ms"


def compare_reports(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare two saved benchmark reports by fixture name and compute speedups."""
    suite = str(candidate.get("suite") or baseline.get("suite") or "kernels")
    key = _metric_key(suite)
    base_map = {r["fixture"]: r for r in baseline.get("results", [])}
    cand_map = {r["fixture"]: r for r in candidate.get("results", [])}
    common = [name for name in base_map if name in cand_map]
    rows: list[dict[str, Any]] = []
    for name in common:
        b_ms = float(base_map[name][key])
        c_ms = float(cand_map[name][key])
        speedup = (b_ms / c_ms) if c_ms > 0 else 0.0
        delta_ms = c_ms - b_ms
        delta_pct = ((c_ms - b_ms) / b_ms * 100.0) if b_ms > 0 else 0.0
        row: dict[str, Any] = {
            "fixture": name,
            "baseline_ms": round(b_ms, 4),
            "candidate_ms": round(c_ms, 4),
            "delta_ms": round(delta_ms, 4),
            "delta_pct": round(delta_pct, 2),
            "speedup": round(speedup, 3),
        }
        if "gb_s" in base_map[name] and "gb_s" in cand_map[name]:
            row["baseline_gb_s"] = base_map[name]["gb_s"]
            row["candidate_gb_s"] = cand_map[name]["gb_s"]
        rows.append(row)
    return {
        "schema": 1,
        "suite": suite,
        "metric": key,
        "baseline_git": (baseline.get("environment") or {}).get("git"),
        "candidate_git": (candidate.get("environment") or {}).get("git"),
        "baseline_gpu": (baseline.get("environment") or {}).get("gpu"),
        "candidate_gpu": (candidate.get("environment") or {}).get("gpu"),
        "rows": rows,
    }


def _env_header(report: dict[str, Any]) -> str:
    env = report.get("environment") or {}
    git = env.get("git") or {}
    sha = git.get("sha") or "unknown"
    if git.get("dirty"):
        sha += "*"
    gpu = env.get("gpu") or env.get("chip") or "unknown GPU"
    ram = f"{env['ram_gib']} GiB" if env.get("ram_gib") else "RAM?"
    return f"{gpu} · {ram} · git {sha} · {env.get('timestamp_utc', '')}"


def format_table(report: dict[str, Any]) -> str:
    """Format a kernel or vision benchmark report as a compact terminal table."""
    lines = [f"Ygaraty Bench ({report['suite']}) · {_env_header(report)}", ""]
    if report["suite"] == "kernels":
        cols = [("FIXTURE", "KERNEL", "MEDIAN ms", "MIN ms", "GB/s", "GFLOP/s")]
        for r in report["results"]:
            cols.append((
                str(r["fixture"]),
                str(r["kernel"]),
                f"{r['median_ms']:.3f}",
                f"{r['min_ms']:.3f}",
                f"{r['gb_s']:.1f}",
                f"{r['gflops']:.1f}",
            ))
        widths = [max(len(row[i]) for row in cols) for i in range(len(cols[0]))]
        for idx, row in enumerate(cols):
            lines.append(
                f"  {row[0]:<{widths[0]}}  {row[1]:<{widths[1]}}  "
                f"{row[2]:>{widths[2]}}  {row[3]:>{widths[3]}}  "
                f"{row[4]:>{widths[4]}}  {row[5]:>{widths[5]}}"
            )
            if idx == 0:
                lines.append("  " + "  ".join("-" * w for w in widths))
    elif report["suite"] == "vision":
        cfg = report.get("config") or {}
        lines.append(
            f"  mmproj: {report.get('mmproj')} "
            f"({cfg.get('layers')}L, {cfg.get('hidden')}d, proj={cfg.get('projection_dim')})"
        )
        lines.append("")
        for r in report["results"]:
            lines.append(
                f"  {r['fixture']} ({r['width']}x{r['height']} · {r['n_patches']} patches -> {r['n_tokens']} tok): "
                f"batched GPU {r['batched_gpu_ms']:.2f} ms (min {r['batched_gpu_min_ms']:.2f} ms) · "
                f"{r['dispatches']} dispatches"
            )
            kcols = [("KERNEL", "CALLS", "TOTAL ms", "AVG us", "SHARE")]
            for k in r.get("kernels", []):
                kcols.append((
                    str(k["kernel"]),
                    str(k["calls"]),
                    f"{k['total_ms']:.2f}",
                    f"{k['avg_us']:.1f}",
                    f"{k['pct']:.1f}%",
                ))
            kw = [max(len(row[i]) for row in kcols) for i in range(len(kcols[0]))]
            for j, krow in enumerate(kcols):
                lines.append(
                    f"    {krow[0]:<{kw[0]}}  {krow[1]:>{kw[1]}}  "
                    f"{krow[2]:>{kw[2]}}  {krow[3]:>{kw[3]}}  {krow[4]:>{kw[4]}}"
                )
                if j == 0:
                    lines.append("    " + "  ".join("-" * w for w in kw))
            lines.append("")
    return "\n".join(lines).rstrip()


def format_markdown(report: dict[str, Any]) -> str:
    """Format a benchmark report as GitHub-flavored Markdown for research/ docs."""
    lines = [f"### Ygaraty Bench (`{report['suite']}`)", "", f"> {_env_header(report)}", ""]
    if report["suite"] == "kernels":
        lines.append("| Fixture | Kernel | Median (ms) | Min (ms) | Bandwidth (GB/s) | Compute (GFLOP/s) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in report["results"]:
            lines.append(
                f"| `{r['fixture']}` | `{r['kernel']}` | {r['median_ms']:.3f} | "
                f"{r['min_ms']:.3f} | {r['gb_s']:.1f} | {r['gflops']:.1f} |"
            )
    elif report["suite"] == "vision":
        for r in report["results"]:
            lines.append(
                f"#### `{r['fixture']}` ({r['width']}×{r['height']}, {r['n_patches']} patches → {r['n_tokens']} tokens, "
                f"**{r['batched_gpu_ms']:.2f} ms** batched GPU)"
            )
            lines.append("")
            lines.append("| Kernel | Calls | Total (ms) | Avg (µs) | Share |")
            lines.append("|---|---:|---:|---:|---:|")
            for k in r.get("kernels", []):
                lines.append(
                    f"| `{k['kernel']}` | {k['calls']} | {k['total_ms']:.2f} | "
                    f"{k['avg_us']:.1f} | {k['pct']:.1f}% |"
                )
            lines.append("")
    return "\n".join(lines).rstrip()


def format_compare_table(diff: dict[str, Any]) -> str:
    lines = [f"Ygaraty Bench Compare ({diff['suite']} · {diff['metric']})", ""]
    cols = [("FIXTURE", "BASELINE ms", "CANDIDATE ms", "DELTA", "SPEEDUP")]
    for r in diff["rows"]:
        cols.append((
            str(r["fixture"]),
            f"{r['baseline_ms']:.3f}",
            f"{r['candidate_ms']:.3f}",
            f"{r['delta_pct']:+.1f}%",
            f"{r['speedup']:.2f}x",
        ))
    widths = [max(len(row[i]) for row in cols) for i in range(len(cols[0]))]
    for idx, row in enumerate(cols):
        lines.append(
            f"  {row[0]:<{widths[0]}}  {row[1]:>{widths[1]}}  "
            f"{row[2]:>{widths[2]}}  {row[3]:>{widths[3]}}  {row[4]:>{widths[4]}}"
        )
        if idx == 0:
            lines.append("  " + "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def format_compare_markdown(diff: dict[str, Any]) -> str:
    lines = [
        f"### Ygaraty Bench Compare (`{diff['suite']}` · `{diff['metric']}`)",
        "",
        "| Fixture | Baseline (ms) | Candidate (ms) | Delta | Speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in diff["rows"]:
        lines.append(
            f"| `{r['fixture']}` | {r['baseline_ms']:.3f} | {r['candidate_ms']:.3f} | "
            f"{r['delta_pct']:+.1f}% | **{r['speedup']:.2f}×** |"
        )
    return "\n".join(lines)


def save_report(report: dict[str, Any], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return dest
