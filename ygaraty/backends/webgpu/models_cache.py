"""Local model cache management: ygaraty pull, ygaraty ls, and ygaraty rm."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from .checkpoints import source


def _ygaraty_cache_roots() -> list[tuple[str, Path]]:
    roots = [
        ("ygaraty-hf", source.hf_cache_root()),
        ("ygaraty-models", (Path.home() / ".cache" / "ygaraty" / "models").resolve()),
    ]
    hub_env = os.environ.get("HF_HUB_CACHE")
    if hub_env:
        hub = Path(hub_env).expanduser().resolve()
    else:
        hf_home = Path(
            os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")
        ).expanduser().resolve()
        hub = hf_home / "hub"
    roots.append(("hf-hub", hub))
    return roots


def _dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def list_cached_models() -> list[dict]:
    """Scan Ygaraty and HF caches for local GGUF model folders."""
    rows: list[dict] = []
    seen: set[Path] = set()
    for origin, root in _ygaraty_cache_roots():
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            target_dirs = [child]
            if origin == "hf-hub" and child.name.startswith("models--"):
                snaps = child / "snapshots"
                if snaps.is_dir():
                    target_dirs = [d for d in sorted(snaps.iterdir()) if d.is_dir()]
            for d in target_dirs:
                ggufs = list(d.glob("*.gguf")) + list(d.glob("*/*.gguf"))
                candidates = source._group_gguf_paths(ggufs)
                if not candidates:
                    continue
                resolved = d.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                display = (
                    child.name.replace("models--", "", 1).replace("--", "/")
                    if "--" in child.name
                    else child.name
                )
                quants = sorted({source._extract_quant(f"{c[1].parent.name}/{c[0]}") or c[0] for c in candidates})
                mtp, ngram, dflash = source._find_sidecars(d, candidates[0][2])
                sidecars = [
                    name
                    for name, present in (("MTP", mtp), ("DFlash2", dflash), ("n-gram", ngram))
                    if present
                ]
                rows.append(
                    dict(
                        name=display,
                        source=origin,
                        path=str(child.resolve()),
                        quants=quants,
                        shards=sum(len(c[2]) for c in candidates),
                        size_bytes=_dir_size(child),
                        sidecars=sidecars,
                        removable=origin != "hf-hub",
                    )
                )
    return rows


def run_pull(args) -> int:
    layout = source.resolve_model_source(args.model, quant=getattr(args, "quant", None))
    if layout is None:
        raise ValueError(
            f"{args.model!r} is not a local path or Hugging Face GGUF repo. "
            "Example: ygaraty pull unsloth/Qwen4-35B-A3B-GGUF:IQ2_S"
        )
    total_gb = sum(p.stat().st_size for p in layout.shards if p.is_file()) / 1e9
    sidecars = [
        name
        for name, val in (("MTP", layout.mtp_gguf), ("DFlash2", layout.dflash_dir), ("n-gram", layout.ngram_gguf))
        if val
    ]
    print(f"Ready: {layout.gguf}")
    print(
        f"  Family: {layout.family or 'unknown'} · Quant: {layout.quant or 'unknown'} · "
        f"{len(layout.shards)} shard(s) ({total_gb:.2f} GB)"
    )
    if sidecars:
        print(f"  Sidecars: {', '.join(sidecars)}")
    return 0


def run_ls(args) -> int:
    rows = list_cached_models()
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2))
        return 0
    if not rows:
        print("No cached GGUF models found. Pull one with: ygaraty pull org/repo:IQ2_S")
        return 0
    for r in rows:
        gb = r["size_bytes"] / 1e9
        extras = f" · sidecars: {', '.join(r['sidecars'])}" if r["sidecars"] else ""
        print(
            f"{r['name']}  [{', '.join(r['quants'])}]  {gb:.2f} GB  ({r['source']}{extras})\n"
            f"  {r['path']}"
        )
    return 0


def run_rm(args) -> int:
    target = args.target.strip()
    allowed_roots = [
        source.hf_cache_root(),
        (Path.home() / ".cache" / "ygaraty" / "models").resolve(),
    ]
    matches = []
    for r in list_cached_models():
        if not r["removable"]:
            continue
        p = Path(r["path"]).resolve()
        if r["name"] == target or p.name == target or str(p) == target:
            if any(root in p.parents for root in allowed_roots):
                matches.append((r["name"], p))
    if not matches:
        raise ValueError(
            f"No removable Ygaraty cache entry matching {target!r} "
            "(run 'ygaraty ls' to see cached models; HF_HOME entries are never deleted)"
        )
    for name, path in matches:
        shutil.rmtree(path)
        print(f"Removed {name} ({path})")
    return 0


def add_parsers(commands):
    pull = commands.add_parser("pull", help="Download a Hugging Face GGUF model into the local cache")
    pull.add_argument("model", help="HF repo (org/repo[:QUANT]) or registry alias")
    pull.add_argument("--quant", help="Quantization selector (e.g. IQ2_S, Q4_K_M)")

    ls = commands.add_parser("ls", help="List locally cached GGUF models across Ygaraty and HF_HOME")
    ls.add_argument("--json", action="store_true", help="Output as JSON")

    rm = commands.add_parser("rm", help="Remove a model from Ygaraty's local cache")
    rm.add_argument("target", help="Model name or cache directory name from 'ygaraty ls'")
