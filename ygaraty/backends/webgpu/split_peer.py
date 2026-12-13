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
        if (layout and len(layout.shards) == 1
                and layout.gguf.stat().st_size == job["size"]):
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
            job["model"], quant=quant, quiet=True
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

    path = find_model(job, True)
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
            raise ValueError("Stage transfer interrupted")
        n -= len(part)
        yield part


def stage_digest(path, ranges, output=None):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for offset, size in ranges:
            src.seek(offset)
            for block in blocks(src, size):
                digest.update(block)
                if output is not None:
                    output.write(block)
    return digest.digest()


def send_stage(path, ranges):
    digest = stage_digest(path, ranges, sys.stdout.buffer)
    sys.stdout.buffer.write(digest)


def stage_path(job):
    signature = json.dumps(
        [job["model"], job["pins"], job["ranges"]], sort_keys=True
    )
    name = hashlib.sha256(signature.encode()).hexdigest()
    return Path.home() / ".cache/ygaraty/stages" / (name + ".gguf")


def stage_space(job):
    folder = stage_path(job).parent
    folder.mkdir(parents=True, exist_ok=True)
    required = sum(n for _, n in job["ranges"]) + (64 << 20)
    return required, shutil.disk_usage(folder).free


def receive_stage(job, stream):
    path = stage_path(job)
    ranges = job["ranges"]
    required, free = stage_space(job)
    if required > free:
        raise ValueError("Insufficient free disk for assigned stage")
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / "partial"
        with partial.open("xb") as out:
            out.truncate(job["size"])
            for offset, n in ranges:
                out.seek(offset)
                for data in blocks(stream, n):
                    digest.update(data)
                    out.write(data)
        if digest.digest() != stream.read(32):
            raise ValueError("Stage checksum mismatch")
        partial.replace(path)
    return str(path)


def cached(job):
    path = find_model(job) or stage_path(job)
    if path.is_file() and path.stat().st_size == job["size"]:
        return str(path)


def candidate(job):
    """Try one larger sparse stage, without trusting file size as identity."""
    folder = stage_path(job).parent
    required = sum(n for _, n in job["ranges"])
    for path in folder.glob("*.gguf"):
        if path.is_symlink() or not path.is_file():
            continue
        stat = path.stat()
        if stat.st_size == job["size"] and stat.st_blocks * 512 >= required:
            return dict(path=str(path), digest=stage_digest(path, job["ranges"]).hex())


def main():
    os.umask(0o077)
    job = json.loads(sys.stdin.buffer.readline())
    action = job["action"]
    if action == "describe":
        print(json.dumps(describe(job)))
    elif action == "prepare":
        prepare(job)
    elif action == "preflight":
        path = cached(job)
        print(json.dumps(dict(
            path=path,
            space=None if path else stage_space(job),
            candidate=None if path else candidate(job),
        )))
    elif action == "digest":
        print(json.dumps(stage_digest(Path(job["path"]), job["ranges"]).hex()))
    elif action == "send":
        send_stage(Path(job["path"]), job["ranges"])
    elif action == "receive":
        print(json.dumps(receive_stage(job, sys.stdin.buffer)))


if __name__ == "__main__":
    main()
