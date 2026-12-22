"""Serialize detached local bundle pieces and self-test artifacts."""

import json
import os
import stat
import shutil
from pathlib import Path

from ._legacy.chat_contract import chat_format
from .bundle_io import file_digest, range_digest


def sibling_pieces(output):
    """Only reuse completed sibling workspaces, never a global pool."""
    workspace = output.parent
    try:
        siblings = sorted(workspace.parent.iterdir())
    except OSError:
        return
    for other in siblings:
        model = other / "model"
        pieces = model / "pieces"
        if (
            other != workspace
            and not other.is_symlink()
            and not model.is_symlink()
            and not pieces.is_symlink()
            and (other / "bootstrap.json").is_file()
            and (model / "bundle.json").is_file()
            and pieces.is_dir()
        ):
            yield pieces


def link_piece(target, candidates, length, digest):
    for directory in candidates:
        path = directory / target.name
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != length:
                continue
            if hasattr(os, "getuid") and info.st_uid != os.getuid():
                continue
            os.link(path, target, follow_symlinks=False)
        except (OSError, NotImplementedError):
            continue  # Unsupported filesystem, concurrent removal or link limit.
        try:
            if not target.is_symlink() and file_digest(target) == digest:
                return True
        except (OSError, ValueError):
            pass
        target.unlink()
    return False


def export_bundle(
    session, output, tokenizer, *, worker_weights=False, share_pieces=False
):
    """Serialize prepared data; byte copies and NumPy serialization only."""
    import numpy as np

    output = Path(output)
    (output / "pieces").mkdir()
    (output / "selftest").mkdir()
    candidates = list(sibling_pieces(output)) if share_pieces else []
    files = {}
    for name, (source, offset, length) in session.files.items():
        digest = session.hashes[name]
        if len(digest) != 64 or any(
            c not in "0123456789abcdef" for c in digest
        ):
            raise ValueError("Invalid prepared weight hash")
        relative = f"pieces/{digest}.bin"
        target = output / relative
        if worker_weights:
            # Each native worker verifies its assigned GGUF ranges.
            actual = digest
        elif target.exists() or link_piece(target, candidates, length, digest):
            actual = range_digest(source, offset, length)
            if target.stat().st_size != length:
                raise ValueError("Conflicting content-addressed piece length")
        else:
            with target.open("xb") as destination:
                actual = range_digest(
                    source, offset, length, output=destination
                )
            if share_pieces and os.name == "posix":
                target.chmod(target.stat().st_mode & ~0o222)
        if actual != digest:
            raise ValueError("Weight source changed during preparation")
        files[name] = dict(
            path=relative, offset=0, length=length, sha256=digest
        )
    pins, test_files, expected = {}, {}, []
    for index, (name, content) in enumerate(session.test_files.items()):
        relative = f"selftest/input-{index}.bin"
        (output / relative).write_bytes(content)
        test_files[name] = relative
        pins[relative] = file_digest(output / relative)
    for index, reference in enumerate(session.expected):
        relative = f"selftest/expected-{index}.npy"
        np.save(output / relative, reference, allow_pickle=False)
        expected.append(relative)
        pins[relative] = file_digest(output / relative)
    shutil.copyfile(tokenizer, output / "tokenizer.json")
    pins["tokenizer.json"] = file_digest(output / "tokenizer.json")
    stages = json.loads(json.dumps(session.stages))
    for stage in stages:
        if stage["fixture"].get("ice"):
            raise ValueError("Stored bundles must not carry ICE credentials")
        stage["fixture"].pop("ice", None)
        stage["fixture"]["route"] = "relay"
    data = dict(
        format="ygaraty-webgpu-v1",
        stages=stages,
        files=files,
        test_files=test_files,
        selftest=session.selftest,
        expected=expected,
        tokenizer="tokenizer.json",
        eos=session.eos,
        options=dict(
            capacity=session.args.capacity,
            generate=session.args.generate,
            chunk=session.args.chunk,
            kv=session.args.kv,
            chat=chat_format(session.chat_style),
        ),
        distribution_plan=session.distribution_plan,
        artifact_digests=pins,
    )
    if worker_weights:
        data["storage"] = {"backend": "worker"}
    manifest = output / ".bundle.pending.json"
    payload = json.dumps(data, indent=2)
    if len(payload.encode()) > 16 << 20:
        raise ValueError("Bundle manifest exceeds 16 MiB")
    with manifest.open("x") as handle:
        handle.write(payload + "\n")
