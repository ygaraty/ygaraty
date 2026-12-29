"""Local model cache management: ygaraty pull, ygaraty ls, and ygaraty rm."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from ygaraty.checkpoints import source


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


def cached_groups():
    """Yield complete GGUF groups without sizing entire cache directories."""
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
                yield origin, child, display, d, candidates


def list_cached_models() -> list[dict]:
    """Scan Ygaraty and HF caches for local GGUF model folders."""
    rows: list[dict] = []
    for origin, child, display, folder, candidates in cached_groups():
        quants = sorted({source._extract_quant(f"{c[1].parent.name}/{c[0]}") or c[0] for c in candidates})
        mtp, ngram, dflash = source._find_sidecars(folder, candidates[0][2])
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
    remote_name = getattr(args, "remote", None)
    if remote_name:
        import shlex
        import subprocess
        from . import remotes

        profile = remotes.lookup(remote_name)
        pull_args = ["pull", args.model]
        if getattr(args, "quant", None):
            pull_args.extend(["--quant", args.quant])
        remote_cmd = (
            'export PATH="$HOME/.local/share/ygaraty/venv/bin:/opt/homebrew/bin:$PATH"; '
            "py=$(command -v python3); yg=$(command -v ygaraty); "
            'if [ -n "$yg" ] && [ -x "$(dirname "$yg")/python" ]; then '
            'py="$(dirname "$yg")/python"; fi; '
            'exec "$py" -m ygaraty ' + shlex.join(pull_args)
        )
        ssh_opts = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ControlMaster=no",
            "-S",
            "none",
        ]
        if profile.get("port"):
            ssh_opts.extend(["-p", str(profile["port"])])
        return subprocess.call([*ssh_opts, profile["destination"], remote_cmd])
    if getattr(args, "quant", None) == "auto":
        from ygaraty.backends.webgpu.catalog import auto_quant

        args.quant = auto_quant(args.model)
    layout = source.resolve_model_source(args.model, quant=getattr(args, "quant", None))
    if layout is None:
        from ygaraty.backends.webgpu.catalog import unknown_model

        raise unknown_model(args.model)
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
        if getattr(args, "dry_run", False):
            print(f"Would remove {name} · {_dir_size(path)/2**30:.2f} GiB · {path}")
            continue
        shutil.rmtree(path)
        print(f"Removed {name} ({path})")
    return 0


def cache_inventory():
    """Count regular files once. Never follow links outside a cache."""
    roots = _ygaraty_cache_roots() + [
        ("native", Path.home() / ".cache/ygaraty/native"),
        ("stages", Path.home() / ".cache/ygaraty/stages"),
        ("workspace", Path(os.getenv("YGARATY_WORKSPACE_ROOT", "runs"))),
    ]
    seen = set()
    for kind, root in roots:
        if not root.is_dir():
            continue
        size = 0
        partials, bundles = [], []
        for parent, _, names in os.walk(root):
            for name in names:
                path = Path(parent) / name
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    info = path.stat()
                except OSError:
                    continue
                identity = (info.st_dev, info.st_ino)
                if identity not in seen:
                    seen.add(identity)
                    size += info.st_blocks * 512 if kind == "stages" and hasattr(info, "st_blocks") else info.st_size
                if name.endswith((".part", ".incomplete")):
                    partials.append(str(path))
                if name == "bundle.json":
                    bundles.append(str(path))
        yield dict(kind=kind, path=str(root), bytes=size,
                   partials=sorted(partials), bundles=sorted(bundles))


def run_cache(args):
    if getattr(args, "action", None) == "clear":
        from .cache_clear import run

        return run(args)
    if getattr(args, "resume", None):
        part = args.resume.expanduser().resolve()
        root = source.hf_cache_root().resolve()
        if not part.is_relative_to(root) or not part.is_file() or not part.name.endswith(".gguf.part"):
            raise ValueError("Choose a .gguf.part file in the Ygaraty HF cache")
        folder, *names = part.relative_to(root).parts
        repo = folder.replace("--", "/", 1)
        if not names or not source.HF_REPO_RE.fullmatch(repo):
            raise ValueError("Cannot determine the HF repository from this path")
        target = part.with_suffix("")
        if target.exists() or target.is_symlink():
            raise ValueError("Destination already exists. Inspect the cache first.")
        relative = "/".join(names).removesuffix(".part")
        sizes, digests = {}, {}
        files = source._list_hf_ggufs(repo, sizes=sizes, digests=digests)
        if relative not in files or not sizes.get(relative):
            raise ValueError("Cannot verify the remote GGUF size")
        source._download_hf_file(
            repo, relative, target, quiet=args.json,
            expected_size=sizes[relative], expected_sha256=digests.get(relative),
        )
        print(json.dumps({"path": str(target)}) if args.json else f"Ready: {target}")
        return 0
    rows = list(cache_inventory())
    total = sum(row["bytes"] for row in rows)
    if args.json:
        print(json.dumps(dict(total_bytes=total, locations=rows), indent=2))
        return 0
    print(f"Cache inventory · {total / 2**30:.2f} GiB")
    for row in rows:
        print(f"  {row['kind']:<16} {row['bytes'] / 2**30:>6.2f} GiB  {row['path']}")
        for item in row["partials"]:
            print(f"    Incomplete  {item}")
        for item in row["bundles"]:
            print(f"    Bundle      {item}")
    return 0


def add_parsers(commands):
    cache = commands.add_parser("cache", help="Inspect cache and workspace disk usage")
    cache.add_argument("--resume", metavar="PART", type=Path, help="Resume a Ygaraty GGUF .part download")
    cache.add_argument("--json", action="store_true", help="Print the inventory as JSON")
    actions = cache.add_subparsers(dest="action")
    clear = actions.add_parser("clear", help="Preview and remove idle Ygaraty model caches",
                               description="Clear this computer's model downloads, partial files, split stages and native builds. Keeps workspaces, credentials and history.")
    target = clear.add_mutually_exclusive_group()
    target.add_argument("--remote", metavar="NAME", help="Only clear a configured SSH worker")
    target.add_argument("--all", action="store_true", help="Include this computer and every configured SSH worker")
    clear.add_argument("--dry-run", action="store_true", help="Show eligible files and estimated space without deleting")
    clear.add_argument("--yes", action="store_true", help="Confirm deletion without a prompt")
    clear.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Machine-readable results. Requires --dry-run or --yes")
    pull = commands.add_parser("pull", help="Download a Hugging Face GGUF model into the local cache")
    pull.add_argument("model", help="HF repo (org/repo[:QUANT]) or registry alias")
    pull.add_argument("--quant", help="Quantization selector (e.g. IQ2_S, Q4_K_M)")
    pull.add_argument("--remote", metavar="NAME", help="Download directly onto a configured SSH worker")

    ls = commands.add_parser("ls", help="List locally cached GGUF models across Ygaraty and HF_HOME")
    ls.add_argument("--json", action="store_true", help="Output as JSON")

    rm = commands.add_parser("rm", help="Remove a model from Ygaraty's local cache")
    rm.add_argument("--dry-run", action="store_true", help="Preview the exact cache directory and size without deleting")
    rm.add_argument("target", help="Model name or cache directory name from 'ygaraty ls'")
