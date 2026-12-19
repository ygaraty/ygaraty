"""Remote operations sent as static Python by SSH. Requests arrive via stdin."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def find_model(job, download=False):
    from ygaraty.backends.webgpu import models_cache
    from ygaraty.backends.webgpu.checkpoints import source

    repo, quant = job["repo"], job["quant"]
    if hasattr(source, "cached_layout"):
        layout = source.cached_layout(repo, quant)
        if (
            layout
            and len(layout.shards) == 1
            and layout.gguf.stat().st_size == job["size"]
        ):
            return layout.gguf
    for row in models_cache.list_cached_models():
        if row["name"].lower() not in (
            repo.lower(),
            repo.split("/")[-1].lower(),
        ):
            continue
        if quant not in row["quants"]:
            continue
        try:
            layout = source.discover_local_gguf(Path(row["path"]), quant=quant)
        except ValueError:
            continue
        if (
            len(layout.shards) == 1
            and layout.gguf.stat().st_size == job["size"]
        ):
            return layout.gguf
    if download:
        layout = source.resolve_model_source(
            job["model"], quant=quant, quiet=False
        )
        if (
            layout is None
            or len(layout.shards) != 1
            or layout.gguf.stat().st_size != job["size"]
        ):
            raise ValueError("Expected a complete single-file registry GGUF")
        return layout.gguf


def describe(job):
    from ygaraty.models.qwen import inspect_qwen35_gguf, inspect_qwen3moe_gguf

    path = find_model(job, download=not job.get("preview"))
    if path is None:
        return None
    if job["family"] == "inkling2":
        from ygaraty.models.inkling2_tape import inspect_inkling2_gguf

        read = inspect_inkling2_gguf
    else:
        read = (
            inspect_qwen35_gguf
            if job["family"] == "qwen35"
            else inspect_qwen3moe_gguf
        )
    model = read(path, context=job["context"])
    return dict(
        path=str(path), config=model["config"], tensors=model["tensors"]
    )


def prepare(job):
    from ygaraty.backends.webgpu.bundles import BundleBuilder, Checkpoint
    from ygaraty.backends.webgpu.checkpoints.source import checkpoint_metadata

    path = Path(job["path"])
    config, tokenizer = checkpoint_metadata(
        path.parent, job["metadata"], quiet=True
    )
    builder = BundleBuilder(
        Checkpoint(path, config, tokenizer),
        splits=tuple(job["bounds"]),
        context_tokens=job["context"],
        max_output_tokens=job["tokens"],
    )
    root = Path.home() / ".cache/ygaraty"
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "bundle"
        # Older installations also export pieces. Keep those on the source
        # and clean them up as soon as the metadata has crossed the pipe.
        if "worker_weights" in inspect.signature(builder.prepare).parameters:
            builder.prepare(folder, worker_weights=True)
        else:
            if shutil.disk_usage(root).free < job["size"] + (256 << 20):
                raise ValueError(
                    "Update the source worker for metadata-only preparation"
                )
            builder.prepare(folder)
        files = [
            folder / "bundle.json",
            folder / "tokenizer.json",
            *sorted((folder / "selftest").iterdir()),
        ]
        print(
            json.dumps(
                {str(p.relative_to(folder)): p.stat().st_size for p in files}
            ),
            flush=True,
        )
        for p in files:
            with p.open("rb") as src:
                shutil.copyfileobj(src, sys.stdout.buffer)


def blocks(stream, n):
    while n:
        part = stream.read(min(n, 1 << 20))
        if not part:
            raise ConnectionError("Stage transfer interrupted")
        n -= len(part)
        yield part


CHUNK = 8 << 20


def partial_path(job):
    # Independent of the prepared bundle so a read-only preview can find it.
    return stage_path(dict(job, pins=[])).with_suffix(".part")


def chunk_hashes(path, ranges, limit=None):
    """Hash complete chunks in transfer order, ignoring sparse holes."""
    hashes = []
    digest = hashlib.sha256()
    remaining = CHUNK
    with path.open("rb") as src:
        end = os.fstat(src.fileno()).st_size
        for offset, size in ranges:
            src.seek(offset)
            while size and src.tell() < end:
                data = src.read(min(size, remaining, 1 << 20))
                if not data:
                    return hashes
                digest.update(data)
                size -= len(data)
                remaining -= len(data)
                if not remaining:
                    hashes.append(digest.hexdigest())
                    if len(hashes) == limit:
                        return hashes
                    digest = hashlib.sha256()
                    remaining = CHUNK
            if size:
                break
    return hashes


def stage_digest(path, ranges, output=None, skip=0):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for offset, size in ranges:
            src.seek(offset)
            for block in blocks(src, size):
                digest.update(block)
                if output is not None:
                    if skip < len(block):
                        output.write(block[skip:])
                    skip = max(0, skip - len(block))
    return digest.digest()


def send_stage(path, ranges, skip=0):
    digest = stage_digest(path, ranges, sys.stdout.buffer, skip)
    sys.stdout.buffer.write(digest)


def stage_path(job):
    signature = json.dumps(
        [job["model"], job["pins"], job["ranges"]], sort_keys=True
    )
    name = hashlib.sha256(signature.encode()).hexdigest()
    return Path.home() / ".cache/ygaraty/stages" / (name + ".gguf")


def stage_space(job):
    folder = stage_path(job).parent
    while not folder.exists():
        folder = folder.parent
    required = sum(n for _, n in job["ranges"]) + (64 << 20)
    return required, shutil.disk_usage(folder).free


def receive_stage(job, stream):
    import fcntl

    path = stage_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(job)
    skip = job.get("skip", 0)
    digest = hashlib.sha256()
    fd = os.open(partial, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(fd), partial.stat()):
            raise ValueError("Stage transfer changed during startup")
        required, free = stage_space(job)
        if required - skip > free:
            raise ValueError("Insufficient free disk for assigned stage")
        if not skip:
            out.truncate(0)
        for offset, n in job["ranges"]:
            out.seek(offset)
            saved = min(skip, n)
            for data in blocks(out, saved):
                digest.update(data)
            skip -= saved
            for data in blocks(stream, n - saved):
                digest.update(data)
                out.write(data)
        if digest.digest() != stream.read(32):
            raise ValueError("Stage checksum mismatch")
        out.truncate(job["size"])
        out.flush()
        partial.replace(path)
    return str(path)


def cached(job):
    path = find_model(job)
    if not path and job.get("preview"):
        return None
    path = path or stage_path(job)
    if path.is_file() and path.stat().st_size == job["size"]:
        return str(path)


def candidate(job):
    """Try one larger sparse stage, without trusting file size as identity."""
    folder = stage_path(job).parent
    required = sum(n for _, n in job["ranges"])
    files = (
        p for p in folder.glob("*.gguf") if not p.is_symlink() and p.is_file()
    )
    for path in sorted(files, key=lambda p: p.stat().st_blocks, reverse=True):
        stat = path.stat()
        if stat.st_size == job["size"] and stat.st_blocks * 512 >= required:
            return dict(
                path=str(path), digest=stage_digest(path, job["ranges"]).hex()
            )


def main():
    os.umask(0o077)
    job = json.loads(sys.stdin.buffer.readline())
    if job.get("internal_cache"):
        os.environ["YGARATY_HF_CACHE_DIR"] = str(Path.home() / ".cache/ygaraty/hf-internal")
    action = job["action"]
    if action == "describe":
        print(json.dumps(describe(job)))
    elif action == "prepare":
        prepare(job)
    elif action == "preflight":
        path = cached(job)
        partial = partial_path(job)
        chunks = []
        if not path and not partial.is_symlink() and partial.is_file():
            chunks = chunk_hashes(partial, job["ranges"])
        print(
            json.dumps(
                dict(
                    path=path,
                    chunks=chunks,
                    space=None if path else stage_space(job),
                    candidate=None if path else candidate(job),
                )
            )
        )
    elif action == "chunks":
        print(
            json.dumps(
                chunk_hashes(Path(job["path"]), job["ranges"], job["limit"])
            )
        )
    elif action == "digest":
        print(json.dumps(stage_digest(Path(job["path"]), job["ranges"]).hex()))
    elif action == "send":
        send_stage(Path(job["path"]), job["ranges"], job.get("skip", 0))
    elif action == "receive":
        print(json.dumps(receive_stage(job, sys.stdin.buffer)))


if __name__ == "__main__":
    main()
