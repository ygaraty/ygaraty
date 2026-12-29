"""Direct local-folder and Hugging Face GGUF model source resolution.

Lets users run models straight from a local `.gguf` file, a local Hugging Face
download directory, or a Hugging Face repo spec (`org/repo[:QUANT]` or
`hf://org/repo[:QUANT]`) without preparing or repacking bundles.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ygaraty.backends.progress import finish_transfer, stage, transfer
from ygaraty.serving.storage import check_space, preparation_bytes
from .gguf_remote import read_header

SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)
HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
QUANT_TOKEN_RE = re.compile(
    r"(?:^|[-_./])((?:I?Q[1-8]_[A-Z0-9_]+)|(?:BF16|F16|F32))(?:[-_.]|\.gguf$|$)",
    re.I,
)


@dataclass(frozen=True, slots=True)
class ModelRef:
    kind: str  # "local_file" | "local_dir" | "hf_repo" | "registry"
    target: str
    quant: str | None = None
    filename: str | None = None
    revision: str = "main"


@dataclass(frozen=True, slots=True)
class LocalModelLayout:
    gguf: Path
    shards: tuple[Path, ...]
    root: Path
    family: str | None = None
    quant: str | None = None
    mtp_gguf: Path | None = None
    ngram_gguf: Path | None = None
    dflash_dir: Path | None = None
    config_json: Path | None = None
    tokenizer_json: Path | None = None


def hf_cache_root() -> Path:
    env = os.environ.get("YGARATY_HF_CACHE_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache" / "ygaraty" / "hf").resolve()


def standard_hf_hub_dirs(repo: str) -> list[Path]:
    """Return existing snapshot directories in HF_HOME / ~/.cache/huggingface."""
    hub_env = os.environ.get("HF_HUB_CACHE")
    if hub_env:
        hub = Path(hub_env).expanduser()
    else:
        hf_home = Path(
            os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")
        ).expanduser()
        hub = hf_home / "hub"
    snaps = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
    if not snaps.is_dir():
        return []
    return sorted(
        (p for p in snaps.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def parse_model_ref(ref: str, quant: str | None = None) -> ModelRef:
    """Classify a user-supplied model argument into file, dir, HF repo, or alias."""
    raw = ref.strip()
    if not raw:
        raise ValueError("Model reference cannot be empty")

    # 1. Explicit hf:// scheme
    if raw.startswith("hf://"):
        body = raw[5:].strip("/")
        rev = "main"
        q = quant
        if "@" in body.split("/")[1] if "/" in body else False:
            parts = body.split("/")
            parts[1], rev = parts[1].split("@", 1)
            body = "/".join(parts)
        if ":" in body:
            body, tag = body.rsplit(":", 1)
            q = q or tag
        parts = body.split("/")
        if len(parts) < 2:
            raise ValueError(f"Invalid hf:// reference: {ref!r}")
        repo = f"{parts[0]}/{parts[1]}"
        filename = "/".join(parts[2:]) if len(parts) > 2 else None
        return ModelRef("hf_repo", repo, quant=q, filename=filename, revision=rev)

    # 2. Existing local path (check before splitting ':' so Windows/local paths stay safe)
    path = Path(raw).expanduser()
    if path.is_file():
        return ModelRef("local_file", str(path.resolve()), quant=quant)
    if path.is_dir():
        return ModelRef("local_dir", str(path.resolve()), quant=quant)

    # 3. Local path with :QUANT suffix (e.g. ./my-folder:IQ2_S)
    if ":" in raw and not raw.startswith(("http://", "https://")):
        base, tag = raw.rsplit(":", 1)
        p_base = Path(base).expanduser()
        if p_base.is_dir():
            return ModelRef("local_dir", str(p_base.resolve()), quant=quant or tag)
        if HF_REPO_RE.match(base):
            return ModelRef("hf_repo", base, quant=quant or tag)

    # 4. Bare org/repo (Hugging Face)
    if HF_REPO_RE.match(raw):
        return ModelRef("hf_repo", raw, quant=quant)

    # 5. Registry alias (e.g. qwen4-35b-a3b, qwen3.5-9b, s5-nano)
    return ModelRef("registry", raw, quant=quant)


def _extract_quant(name: str) -> str | None:
    m = QUANT_TOKEN_RE.search(name)
    return m.group(1).upper() if m else None


def _is_appledouble(path: Path) -> bool:
    # macOS writes resource forks beside files on some external volumes.
    return path.name.startswith("._")


def _is_sidecar_gguf(name: str) -> bool:
    low = name.lower()
    return (
        low.startswith("mtp-")
        or low.startswith("mtp_")
        or "mmproj" in low
        or "draft" in low
        or "ngram" in low
    )


def find_mmproj_gguf(path_or_dir: str | Path, *, preferred: str | None = None) -> Path | None:
    """Locate a sibling multimodal projector (mmproj*.gguf) beside a GGUF shard or directory."""
    p = Path(path_or_dir).expanduser().resolve()
    root = p if p.is_dir() else p.parent
    if not root.is_dir():
        return None
    if preferred:
        exact = root / preferred
        if not _is_appledouble(exact) and exact.is_file():
            return exact
    candidates = sorted(
        cand for cand in root.glob("*.gguf")
        if not _is_appledouble(cand) and cand.is_file() and "mmproj" in cand.name.lower()
    )
    if not candidates:
        return None
    priority = ("bf16", "f16", "f32", "q8_0")
    for tag in priority:
        for cand in candidates:
            if tag in cand.name.lower():
                return cand
    return candidates[0]


def _group_gguf_paths(paths: list[Path]) -> list[tuple[str, Path, tuple[Path, ...]]]:
    """Group GGUF files into logical model candidates: (label, first_shard, shards)."""
    groups: dict[str, list[tuple[int, Path]]] = {}
    singles: list[tuple[str, Path, tuple[Path, ...]]] = []
    for p in sorted(paths):
        if _is_appledouble(p) or _is_sidecar_gguf(p.name):
            continue
        m = SPLIT_RE.match(p.name)
        if m:
            key = str(p.parent / m.group("stem"))
            groups.setdefault(key, []).append((int(m.group("idx")), p))
        else:
            label = p.stem if p.parent == paths[0].parent else f"{p.parent.name}/{p.stem}"
            singles.append((label, p, (p,)))
    out = list(singles)
    for key, items in sorted(groups.items()):
        items.sort(key=lambda pair: pair[0])
        shards = tuple(p for _, p in items)
        first = shards[0]
        match = SPLIT_RE.match(first.name)
        if len(items) != int(match["total"]) or any(
            idx != expected for expected, (idx, _) in enumerate(items, start=1)
        ):
            continue  # An interrupted transfer is not a cache hit.
        label = match["stem"]
        out.append((label, first, shards))
    return out


def _match_quant(candidates: list[tuple[str, Path, tuple[Path, ...]]], quant: str) -> tuple[str, Path, tuple[Path, ...]] | None:
    q = quant.strip().upper()
    # Exact quant token match first
    exact = []
    partial = []
    for cand in candidates:
        label, first, _ = cand
        hay = f"{first.parent.name}/{label}".upper()
        extracted = _extract_quant(hay)
        if extracted == q or first.parent.name.upper() == q:
            exact.append(cand)
        elif q in hay:
            partial.append(cand)
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return exact[0]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        return partial[0]
    return None


def detect_gguf_family(gguf_path: Path) -> str | None:
    """Detect Ygaraty model family from a GGUF header (fast metadata-only read)."""
    try:
        header = read_header(gguf_path)
    except Exception:
        return None
    arch = (header.architecture() or "").lower()
    tensor_names = set(header.tensors.keys())
    if (
        arch in ("qwen4exp", "qwen4", "qwen3_next", "qwen35moe")
        or any("hc_attn_norm" in k for k in tensor_names)
        or any("ple_key" in k for k in tensor_names)
    ):
        return "qwen4"
    if arch in ("qwen35", "qwen3_5"):
        return "qwen35"
    if arch in ("qwen3moe", "qwen3_moe"):
        return "qwen3moe"
    if arch in ("bienenelfe1", "kolibri1"):
        return "kolibri1"
    if arch == "inkling2_loop":
        return "inkling2"
    return arch or None


def _missing_shards(path):
    match = SPLIT_RE.match(path.name)
    if not match:
        return []
    count = int(match["total"])
    expected = [path.with_name(f"{match['stem']}-{i:05d}-of-{count:05d}.gguf")
                for i in range(1, count + 1)]
    return [p for p in expected if not p.is_file()]


def _cached_ngram(first):
    """Only substitute a compatible PLE table for Qwen4's second shard."""
    if os.getenv("YGARATY_QWEN4_NGRAM_GGUF"):
        return Path(os.environ["YGARATY_QWEN4_NGRAM_GGUF"]).expanduser()
    from .qwen4_ple import NgramConfig

    header = read_header(first)
    if header.architecture() != "qwen4exp":
        return None
    try:
        config = NgramConfig.from_header(header)
        key = header.tensors[f"blk.{header.get('ple.layers')[0]}.ple_key.weight"]
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    rows = max(o + n for o, n in zip(config.offsets, config.sizes))
    roots = [first.parent, first.parent / "ngram",
             Path.home() / ".cache/ygaraty/models/qwen4-35b-a3b",
             hf_cache_root() / "unsloth--Qwen4-35B-A3B-GGUF",
             *standard_hf_hub_dirs("unsloth/Qwen4-35B-A3B-GGUF")]
    for root in roots:
        for path in sorted([*root.glob("*.gguf"), *root.glob("*/*.gguf")]):
            if _is_appledouble(path) or path == first or not path.is_file():
                continue
            if root != first.parent and not ("qwen4" in path.name.lower() or "ngram" in path.name.lower()):
                continue
            try:
                other = read_header(path)
                if other.get("ple.layer_multipliers") is not None and NgramConfig.from_header(other) != config:
                    continue
                table = other.tensors.get("per_layer_token_embd.weight")
                if (table and table.kind in {"IQ4_NL", "Q8_0", "BF16"}
                        and len(table.shape) == 2 and table.shape[0] >= rows
                        and table.shape[1] * len(config.offsets) == key.shape[-1]
                        and table.offset + table.nbytes <= path.stat().st_size):
                    return path.resolve()
            except (OSError, ValueError, EOFError, TypeError):
                continue
    return None


def _find_sidecars(root: Path, primary_shards: tuple[Path, ...]) -> tuple[Path | None, Path | None, Path | None]:
    """Auto-discover sibling MTP GGUF, n-gram GGUF, and DFlash2 directory."""
    primary_set = {p.resolve() for p in primary_shards}
    mtp = None
    ngram = None
    dflash = None
    search_dirs = [root]
    if primary_shards and primary_shards[0].parent != root:
        search_dirs.insert(0, primary_shards[0].parent)

    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.gguf")):
            if _is_appledouble(p) or p.resolve() in primary_set:
                continue
            low = p.name.lower()
            if mtp is None and (low.startswith("mtp-") or low.startswith("mtp_")):
                mtp = p.resolve()
            elif ngram is None and "ngram" in low:
                ngram = p.resolve()
        if dflash is None:
            for cand in (d / "dflash", d / "dflash2", d):
                if (
                    cand.is_dir()
                    and (cand / "config.json").is_file()
                    and (cand / "model.safetensors").is_file()
                ):
                    dflash = cand.resolve()
                    break
    return mtp, ngram, dflash


def discover_local_gguf(path: Path, quant: str | None = None) -> LocalModelLayout:
    """Inspect a local .gguf file or local HF download folder."""
    path = path.expanduser().resolve()
    if path.is_file():
        if _is_appledouble(path):
            raise ValueError(f"{path.name} is macOS metadata. Select {path.name[2:]} instead.")
        m = SPLIT_RE.match(path.name)
        if m:
            stem = m.group("stem")
            total = int(m.group("total"))
            siblings = sorted(path.parent.glob(f"{stem}-*-of-{total:05d}.gguf"))
            shards = tuple(siblings) if siblings else (path,)
            first = shards[0]
        else:
            first, shards = path, (path,)
        root = first.parent
        mtp, ngram, dflash = _find_sidecars(root, shards)
        missing = _missing_shards(path)
        if missing:
            ngram = None
            if (first.name.endswith("-00001-of-00002.gguf")
                    and detect_gguf_family(first) == "qwen4"):
                ngram = _cached_ngram(first)
            if not ngram or not ngram.is_file():
                raise ValueError(f"Missing GGUF shard {missing[0].name}. "
                                 f"Place the complete shard set in {root} and retry.")
        elif m:
            ngram = None  # Never replace part of a complete split model.
        return LocalModelLayout(
            gguf=first,
            shards=shards,
            root=root,
            family=detect_gguf_family(first),
            quant=_extract_quant(first.name),
            mtp_gguf=mtp,
            ngram_gguf=ngram,
            dflash_dir=dflash,
            config_json=root / "config.json" if (root / "config.json").is_file() else None,
            tokenizer_json=root / "tokenizer.json" if (root / "tokenizer.json").is_file() else None,
        )

    if not path.is_dir():
        raise ValueError(f"Model path does not exist: {path}")

    ggufs = list(path.glob("*.gguf")) + list(path.glob("*/*.gguf"))
    candidates = _group_gguf_paths(ggufs)
    if not candidates or (quant and not _match_quant(candidates, quant)):
        for path in sorted(ggufs):
            if _is_appledouble(path):
                continue
            if SPLIT_RE.match(path.name) and _missing_shards(path) and (not quant or quant.lower() in path.name.lower()):
                return discover_local_gguf(path, quant)
    if not candidates:
        raise ValueError(
            f"No .gguf model files found in {path}. "
            "Pass a .gguf file, a folder containing .gguf shards, or a Hugging Face repo ID."
        )
    if quant:
        chosen = _match_quant(candidates, quant)
        if chosen is None:
            avail = ", ".join(_extract_quant(c[0]) or c[0] for c in candidates)
            raise ValueError(
                f"Quant {quant!r} not found in {path}. Available: {avail}"
            )
    elif len(candidates) == 1:
        chosen = candidates[0]
    else:
        avail = ", ".join(_extract_quant(c[0]) or c[0] for c in candidates)
        raise ValueError(
            f"Multiple GGUF quantizations found in {path}: {avail}. "
            "Select one with --quant NAME (or PATH:QUANT)."
        )

    label, first, shards = chosen
    mtp, ngram, dflash = _find_sidecars(path, shards)
    if len(shards) > 1:
        ngram = None
    return LocalModelLayout(
        gguf=first,
        shards=shards,
        root=path,
        family=detect_gguf_family(first),
        quant=_extract_quant(f"{first.parent.name}/{label}"),
        mtp_gguf=mtp,
        ngram_gguf=ngram,
        dflash_dir=dflash,
        config_json=path / "config.json" if (path / "config.json").is_file() else None,
        tokenizer_json=path / "tokenizer.json" if (path / "tokenizer.json").is_file() else None,
    )


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "ygaraty/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _list_hf_ggufs(repo: str, revision: str = "main", opener=None, sizes=None, digests=None) -> list[str]:
    """Query Hugging Face tree API for all .gguf paths in a repo."""
    url = (
        f"https://huggingface.co/api/models/{repo}/tree/"
        f"{urllib.parse.quote(revision, safe='')}?recursive=true"
    )
    req = urllib.request.Request(url, headers=_hf_headers())
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=30) as resp:
            items = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise ValueError(
                f"Hugging Face repo {repo!r} requires authentication (set HF_TOKEN)"
            ) from err
        if err.code == 404:
            raise ValueError(
                f"Hugging Face repo {repo!r} (revision {revision!r}) not found"
            ) from err
        raise ValueError(f"Hugging Face API error ({err.code}) for {repo!r}") from err
    if digests is not None:
        for item in items:
            digest = (item.get("lfs") or {}).get("oid", "")
            if re.fullmatch(r"[a-f0-9]{64}", digest):
                digests[item["path"]] = digest
    if sizes is not None:
        sizes.update({item["path"]: item["size"] for item in items
                      if item.get("type") == "file" and isinstance(item.get("size"), int)})
    return [
        item["path"]
        for item in items
        if item.get("type") == "file" and str(item.get("path", "")).lower().endswith(".gguf")
    ]


def _select_hf_shards(
    repo: str, files: list[str], quant: str | None = None, filename: str | None = None
) -> list[str]:
    """Select all shard paths for one GGUF quantization from an HF file list."""
    if filename:
        matches = [f for f in files if f == filename or Path(f).name == filename]
        if not matches:
            raise ValueError(f"File {filename!r} not found in Hugging Face repo {repo!r}")
        target = matches[0]
        m = SPLIT_RE.match(Path(target).name)
        if m:
            stem = m.group("stem")
            parent = str(Path(target).parent)
            prefix = "" if parent == "." else parent + "/"
            count = int(m["total"])
            expected = [f"{prefix}{stem}-{i:05d}-of-{count:05d}.gguf"
                        for i in range(1, count + 1)]
            for shard in expected:
                if shard not in files:
                    raise ValueError(f"Missing GGUF shard {shard} in {repo}")
            return expected
        return [target]

    fake_root = Path("/_hf")
    fake_paths = [fake_root / f for f in files]
    candidates = _group_gguf_paths(fake_paths)
    if not candidates or (quant and not _match_quant(candidates, quant)):
        for name in files:
            if not _is_appledouble(Path(name)) and SPLIT_RE.match(Path(name).name) and (not quant or quant.lower() in name.lower()):
                return _select_hf_shards(repo, files, filename=name)
    if not candidates:
        raise ValueError(f"No .gguf files found in Hugging Face repo {repo!r}")

    if quant:
        chosen = _match_quant(candidates, quant)
        if chosen is None:
            avail = ", ".join(_extract_quant(c[0]) or c[0] for c in candidates)
            raise ValueError(
                f"Quant {quant!r} not found in {repo!r}. Available: {avail}"
            )
    elif len(candidates) == 1:
        chosen = candidates[0]
    else:
        avail = ", ".join(_extract_quant(c[0]) or c[0] for c in candidates)
        raise ValueError(
            f"Multiple GGUF quantizations in {repo!r}: {avail}. "
            "Specify one with org/repo:QUANT or --quant QUANT."
        )
    return [str(p.relative_to(fake_root)) for p in chosen[2]]


def _download_hf_file(
    repo: str,
    relpath: str,
    dest: Path,
    revision: str = "main",
    opener=None,
    quiet: bool = False,
    expected_sha256=None,
    expected_size=None,
) -> Path:
    label = "Metadata" if dest.suffix == ".json" else "Weights"
    if dest.is_file() and dest.stat().st_size > 0:
        stage(label, f"Reusing {dest.name}", quiet=quiet)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    url = (
        f"https://huggingface.co/{repo}/resolve/"
        f"{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(relpath)}"
    )
    headers = _hf_headers()
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    open_fn = opener or urllib.request.urlopen
    t0 = time.monotonic()
    with open_fn(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        span = resp.headers.get("Content-Range")
        if status == 206 and span:
            bounds = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", span)
            if (not bounds or int(bounds[1]) != existing
                    or int(bounds[2]) + 1 != int(bounds[3])):
                raise ValueError("Unexpected download range. Partial download preserved.")
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        if mode == "wb":
            existing = 0
        total_hdr = resp.headers.get("Content-Length")
        total = (existing + int(total_hdr)) if total_hdr and total_hdr.isdigit() else 0
        if total:
            check_space((dest, total - existing))
        done = existing
        action = "Resuming" if existing else "Downloading"
        stage(label, f"{action} {dest.name}", quiet=quiet, download=True)
        last_print = None
        with open(part, mode) as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if not quiet and (last_print is None or now - last_print >= 1 or done == total):
                    rate = (done - existing) / max(now - t0, 1e-3) / 1e6
                    transfer(done, total, rate)
                    last_print = now
        if not quiet and last_print is not None:
            finish_transfer()
        if not done or (total and done != total):
            raise ValueError(f"Incomplete download of {dest.name}. Retry to resume.")
    elapsed = max(time.monotonic() - t0, 0.001)
    if label == "Weights":
        stage(label, f"{done/1e9:.2f} GB · {(done-existing)/elapsed/1e6:.1f} MB/s", quiet=quiet)
    if expected_size is not None and done != expected_size:
        raise ValueError("Unexpected transfer size. Partial download preserved.")
    if expected_sha256:
        import hashlib

        with part.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected_sha256:
            raise ValueError("GGUF checksum mismatch. Move the partial file aside and retry.")
    part.replace(dest)
    return dest


def checkpoint_metadata(root, repo, *, quiet=False):
    """Use local files first. Never modify a shared Hugging Face snapshot."""
    paths = []
    for name in ("config.json", "tokenizer.json"):
        path = root / name
        if not path.is_file() and repo:
            destination = hf_cache_root() / repo.replace("/", "--") / name
            path = _download_hf_file(repo, name, destination, quiet=quiet)
        paths.append(path)
    return tuple(paths)


def cached_layout(repo, quant=None, cache_root=None):
    """The same read-only cache lookup for launch, previews and the picker."""
    local = (cache_root or hf_cache_root()) / repo.replace("/", "--")
    for folder in [*standard_hf_hub_dirs(repo), local]:
        if folder.is_dir():
            try:
                return discover_local_gguf(folder, quant=quant)
            except ValueError:
                continue
    return None


def resolve_hf_repo(
    repo: str,
    quant: str | None = None,
    filename: str | None = None,
    revision: str = "main",
    cache_root: Path | None = None,
    opener=None,
    quiet: bool = False,
    workspace: Path | None = None,
) -> LocalModelLayout:
    """Resolve a Hugging Face GGUF repo, reusing HF_HOME or downloading into cache."""
    dest_root = (cache_root or hf_cache_root()) / repo.replace("/", "--")
    layout = cached_layout(repo, quant, cache_root)
    if layout:
        stage("Weights", f"Reusing cached {layout.gguf.name}", quiet=quiet)
        return layout

    # 3. Query HF API and download only the needed shard set
    sizes = {}
    files = _list_hf_ggufs(repo, revision=revision, opener=opener, sizes=sizes)
    selected = _select_hf_shards(repo, files, quant=quant, filename=filename)
    remaining = 0
    for name in selected:
        target = dest_root / name
        part = target.with_suffix(".gguf.part")
        size = sizes.get(name, 0)
        if target.is_file() and target.stat().st_size:
            if size and target.stat().st_size != size:
                raise ValueError(f"Incomplete cached GGUF {target}. Move it aside and retry.")
            continue
        remaining += max(0, size - (part.stat().st_size if part.is_file() else 0))
    total = sum(sizes.get(name, 0) for name in selected)
    bundle = 0 if "qwen4" in repo.lower() else preparation_bytes(total, workspace)
    check_space((dest_root, remaining), (workspace, bundle))
    stage("Source", f"{repo} · {len(selected)} GGUF file(s)", quiet=quiet)
    for rel in selected:
        _download_hf_file(
            repo, rel, dest_root / rel, revision=revision, opener=opener, quiet=quiet
        )
    return discover_local_gguf(dest_root, quant=quant)


def ensure_mmproj_gguf(
    repo: str,
    filename: str,
    *,
    revision: str = "main",
    dest_dir: Path | None = None,
    cache_root: Path | None = None,
    opener=None,
    quiet: bool = False,
) -> Path | None:
    """Reuse a cached `mmproj` sidecar or download it from Hugging Face next to the model."""
    search_dirs: list[Path] = []
    if dest_dir is not None:
        search_dirs.append(Path(dest_dir))
    search_dirs.extend(standard_hf_hub_dirs(repo))
    search_dirs.append((cache_root or hf_cache_root()) / repo.replace("/", "--"))
    for folder in search_dirs:
        found = find_mmproj_gguf(folder, preferred=filename)
        if found is not None:
            return found
    target_dir = Path(dest_dir) if dest_dir is not None else ((cache_root or hf_cache_root()) / repo.replace("/", "--"))
    target = target_dir / filename
    try:
        stage("Vision", f"Downloading {filename}", quiet=quiet)
        _download_hf_file(repo, filename, target, revision=revision, opener=opener, quiet=quiet)
        return target if target.is_file() else None
    except Exception:
        # Never block text-only or offline runs if the optional vision sidecar is unavailable.
        return None


def resolve_model_source(
    ref: str,
    quant: str | None = None,
    cache_root: Path | None = None,
    opener=None,
    quiet: bool = False,
    workspace: Path | None = None,
    include_mmproj: bool = True,
) -> LocalModelLayout | None:
    """Resolve a local file, local folder, HF repo, or HF-backed registry model.

    Returns None when the reference is an unknown alias or has no HF source.
    """
    parsed = parse_model_ref(ref, quant=quant)
    if parsed.kind in ("local_file", "local_dir"):
        return discover_local_gguf(Path(parsed.target), quant=parsed.quant)
    if parsed.kind == "hf_repo":
        return resolve_hf_repo(
            parsed.target,
            quant=parsed.quant,
            filename=parsed.filename,
            revision=parsed.revision,
            cache_root=cache_root,
            workspace=workspace,
            opener=opener,
            quiet=quiet,
        )
    # Registry lookup for HF-backed models
    from ygaraty.backends.webgpu import model_registry

    reg = model_registry.load()
    rec = reg.models.get(parsed.target) or reg.models.get(parsed.target.lower())
    if rec and rec.hf is not None:
        layout = resolve_hf_repo(
            rec.hf.repo,
            quant=parsed.quant or rec.hf.quant,
            revision=rec.hf.revision,
            cache_root=cache_root,
            workspace=workspace,
            opener=opener,
            quiet=quiet,
        )
        if include_mmproj and rec.hf.mmproj:
            ensure_mmproj_gguf(
                rec.hf.repo,
                rec.hf.mmproj,
                revision=rec.hf.revision,
                dest_dir=layout.root,
                cache_root=cache_root,
                opener=opener,
                quiet=quiet,
            )
        return layout
    return None


def synthesize_gguf_metadata(gguf_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """Synthesize Hugging Face config.json and tokenizer.json from a standalone GGUF header."""
    from .gguf_remote import read_header

    hdr = read_header(gguf_path, include_tokenizer=True)
    meta = hdr.metadata
    arch = str(hdr.architecture())
    out_dir.mkdir(parents=True, exist_ok=True)

    def _get(suffix: str, default=None):
        key = f"{arch}.{suffix}"
        return meta.get(key, default)

    vocab_tokens = list(meta.get("tokenizer.ggml.tokens") or ())
    vocab_size = (
        int(hdr.tensors["token_embd.weight"].shape[0])
        if "token_embd.weight" in hdr.tensors
        else len(vocab_tokens)
    )
    eos_id = meta.get("tokenizer.ggml.eos_token_id")
    if isinstance(eos_id, int):
        eos_ids = [eos_id]
    elif isinstance(eos_id, (list, tuple)):
        eos_ids = [int(x) for x in eos_id]
    else:
        eos_ids = []
    if vocab_tokens:
        tok_to_id = {tok: idx for idx, tok in enumerate(vocab_tokens)}
        for special in ("<|im_end|>", "<|endoftext|>"):
            sid = tok_to_id.get(special)
            if sid is not None and sid not in eos_ids:
                eos_ids.append(sid)

    if arch in ("qwen3moe", "qwen3_moe"):
        cfg: dict[str, Any] = {
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "num_hidden_layers": int(_get("block_count")),
            "hidden_size": int(_get("embedding_length")),
            "num_attention_heads": int(_get("attention.head_count")),
            "num_key_value_heads": int(_get("attention.head_count_kv")),
            "head_dim": int(_get("attention.key_length", 128)),
            "vocab_size": vocab_size,
            "num_experts": int(_get("expert_count")),
            "num_experts_per_tok": int(_get("expert_used_count")),
            "moe_intermediate_size": int(_get("expert_feed_forward_length")),
            "norm_topk_prob": True,
            "rope_theta": float(_get("rope.freq_base", 10000000.0)),
            "rms_norm_eps": float(_get("attention.layer_norm_rms_epsilon", 1e-6)),
            "max_position_embeddings": int(_get("context_length", 32768)),
            "tie_word_embeddings": "output.weight" not in hdr.tensors,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "eos_token_id": eos_ids or [151645, 151643],
        }
    elif arch in ("qwen35", "qwen3_5"):
        cfg = {
            "model_type": "qwen3_5",
            "num_hidden_layers": int(_get("block_count")),
            "hidden_size": int(_get("embedding_length")),
            "intermediate_size": int(_get("feed_forward_length")),
            "num_attention_heads": int(_get("attention.head_count")),
            "num_key_value_heads": int(_get("attention.head_count_kv")),
            "head_dim": int(_get("attention.key_length", 256)),
            "vocab_size": vocab_size,
            "rope_theta": float(_get("rope.freq_base", 10000000.0)),
            "rms_norm_eps": float(_get("attention.layer_norm_rms_epsilon", 1e-6)),
            "max_position_embeddings": int(_get("context_length", 32768)),
            "tie_word_embeddings": "output.weight" not in hdr.tensors,
            "eos_token_id": eos_ids or [248046, 248044],
        }
    elif arch in ("bienenelfe1", "kolibri1"):
        layers = int(_get("block_count"))
        pat = _get("attention.sliding_window_pattern")
        if isinstance(pat, (list, tuple)) and len(pat) == layers:
            layer_types = ["sliding_attention" if bool(v) else "full_attention" for v in pat]
        else:
            layer_types = ["sliding_attention" if (i % 5) != 4 else "full_attention" for i in range(layers)]
        cfg = {
            "model_type": arch,
            "architectures": ["Bienenelfe1ForCausalLM"] if arch == "bienenelfe1" else ["Kolibri1ForCausalLM"],
            "num_hidden_layers": layers,
            "hidden_size": int(_get("embedding_length")),
            "num_attention_heads": int(_get("attention.head_count")),
            "num_key_value_heads": int(_get("attention.head_count_kv")),
            "head_dim": int(_get("attention.key_length", 128)),
            "vocab_size": vocab_size,
            "num_experts": int(_get("expert_count")),
            "num_experts_per_tok": int(_get("expert_used_count")),
            "moe_intermediate_size": int(_get("expert_feed_forward_length")),
            "shared_expert_intermediate_size": int(_get("expert_shared_feed_forward_length", _get("expert_feed_forward_length"))),
            "norm_topk_prob": bool(_get("expert_weights_norm", False)),
            "rope_theta": float(_get("rope.freq_base", 2000.0)),
            "rms_norm_eps": float(_get("attention.layer_norm_rms_epsilon", 1e-6)),
            "max_position_embeddings": int(_get("context_length", 262144)),
            "use_sliding_window": True,
            "sliding_window": int(_get("attention.sliding_window", 513)),
            "layer_types": layer_types,
            "tie_word_embeddings": "output.weight" not in hdr.tensors,
            "eos_token_id": eos_ids or [127906],
        }
    elif arch == "inkling2_loop":
        cfg = {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "eos_token_id": eos_ids or [200006],
        }
    else:
        raise ValueError(f"Cannot synthesize config.json for GGUF architecture {arch!r}")

    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    merges = list(meta.get("tokenizer.ggml.merges") or ())
    token_types = list(meta.get("tokenizer.ggml.token_type") or ())
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    added = []
    for idx, tok in enumerate(vocab_tokens):
        ttype = token_types[idx] if idx < len(token_types) else 1
        if ttype in (3, 4):  # control / user-defined special token
            added.append({
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            })
    tok_doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    tok_path = out_dir / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_doc))

    tmpl = meta.get("tokenizer.chat_template")
    if isinstance(tmpl, str) and tmpl.strip():
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": tmpl})
        )
    return cfg_path, tok_path
