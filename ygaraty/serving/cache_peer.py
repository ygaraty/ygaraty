"""Model cache cleanup, run locally or sent as static Python source over SSH.

The client can confirm a snapshot but cannot supply deletion paths.
"""

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path


def busy():
    """Cover both managed and foreground workers, including remote download hooks."""
    output = subprocess.check_output(
        ["ps", "-axww", "-o", "pid=,command="],
        text=True,
        errors="replace",
        timeout=5,
        stderr=subprocess.DEVNULL,
    )
    if not re.search(r"(?m)^\s*\d+\s+\S", output):
        raise ValueError("Cannot verify worker activity")
    commands = r"(?:run|launch|serve|pull|join|contribute|prepare|bootstrap|bench|switch|restart|reconnect)\b"
    for line in output.splitlines():
        fields = line.split(None, 1)
        if (
            len(fields) != 2
            or not fields[0].isdigit()
            or int(fields[0]) == os.getpid()
        ):
            continue
        command = fields[1]
        if re.search(
            r"(?:^|[/ ])ygaraty\s+(?:" + commands + r"|cache\s+--resume\b|history\s+rerun\b)",
            command,
        ):
            return True
        if re.search(
            r"(?:^|[/ ])ygaraty-agent\b| -m ygaraty\.backends\.native\.",
            command,
        ):
            return True
        if re.search(r"python[\d.]* (?:-B )?-c _download_fd =", command):
            return True
    return False


def roots():
    base = Path.home() / ".cache/ygaraty"
    return {
        "hf": Path(
            os.getenv("YGARATY_HF_CACHE_DIR") or base / "hf"
        ).expanduser(),
        "models": base / "models",
        "hf-internal": base / "hf-internal",
        "stages": base / "stages",
        "blobs": Path(
            os.getenv("YGARATY_BLOB_CACHE_DIR") or base / "blobs"
        ).expanduser(),
        "native": Path(
            os.getenv("YGARATY_NATIVE_CACHE_DIR") or base / "native"
        ).expanduser(),
    }


def eligible(kind, relative):
    name = relative.name
    if kind == "stages":
        return len(relative.parts) == 1 and re.fullmatch(
            r"[a-f0-9]{64}\.(?:gguf|part)", name
        )
    if kind == "blobs":
        return len(relative.parts) == 1 and re.fullmatch(
            r"[a-f0-9]{64}\.(?:bin|part)|[a-f0-9]{64}\.[0-9]+\.part", name
        )
    if kind == "native":
        if len(relative.parts) == 1:
            return re.fullmatch(
                r"metal-pipelines-.*\.bin|libygaraty\.(?:so|dylib)", name
            )
        return re.fullmatch(
            r"(?:[\w-]+-)?[a-f0-9]{12,64}", relative.parts[0]
        ) and re.fullmatch(
            r"(?:stage(?:-[a-f0-9]+)?\.json|ygaraty-agent|lib[\w-]+\.(?:dylib|so)|[\w-]+\.(?:spv|metallib))(?:\.sha256|\.lock)?",
            name,
        )
    if len(relative.parts) < 2:
        return False
    if name.lower().endswith((".gguf", ".gguf.part", ".gguf.incomplete")):
        return True
    return ("--" in relative.parts[0] or kind == "models") and name in {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat.json",
    }


def protected(root):
    home = Path.home()
    hf_home = Path(
        os.getenv("HF_HOME") or home / ".cache/huggingface"
    ).expanduser()
    hub = Path(os.getenv("HF_HUB_CACHE") or hf_home / "hub").expanduser()
    base = home / ".cache/ygaraty"
    reserved = [
        hub,
        home / ".cache/huggingface/hub",
        Path(os.getenv("YGARATY_WORKSPACE_ROOT") or "runs").expanduser(),
        base / "remote",
        base / "runs",
        Path(os.getenv("XDG_CONFIG_HOME") or home / ".config") / "ygaraty",
        Path(os.getenv("XDG_STATE_HOME") or home / ".local/state") / "ygaraty",
    ]
    if (
        root in (home.resolve(), base.resolve(), Path.cwd().resolve())
        or root in home.resolve().parents
    ):
        return True
    return any(
        p.resolve().is_relative_to(root) or root.is_relative_to(p.resolve())
        for p in reserved
    )


def fail(error):
    raise error


def files(root, kind):
    # fwalk never descends through a child symlink. All stats and deletes
    # are relative to the same opened directory, even if a parent changes.
    device = root.stat().st_dev
    for parent, dirs, names, fd in os.fwalk(
        root, follow_symlinks=False, onerror=fail
    ):
        if (
            os.fstat(fd).st_dev != device
            or {"keys", "snapshots", "blobs"}.intersection(dirs)
            or {
                "bootstrap.json",
                "bundle.json",
                "owner.key",
                "contributor.key",
            }.intersection(names)
        ):
            dirs.clear()
            continue
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            relative = (Path(parent) / name).relative_to(root)
            if not eligible(kind, relative):
                continue
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                continue
            size = info.st_blocks * 512 if kind == "stages" else info.st_size
            identity = (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )
            yield relative, fd, identity, size


def clean(confirm=None):
    if busy():
        return {"skipped": "Active Ygaraty job. Stop it and retry."}
    plans = {}
    groups = {}
    notes = []
    seen = set()
    digest = hashlib.sha256()
    for kind, folder in roots().items():
        root = folder.resolve()
        if root in seen:
            continue
        seen.add(root)
        if not root.is_dir():
            if folder.is_symlink() or str(root).startswith("/Volumes/"):
                notes.append(f"{kind} unavailable")
            continue
        if protected(root):
            notes.append(f"{kind} overlaps protected storage")
            continue
        plan = {}
        for relative, _, identity, size in files(root, kind):
            plan[relative] = identity
            digest.update(
                json.dumps([kind, str(root), str(relative), identity]).encode()
            )
            label = (
                kind
                if kind in ("native", "stages")
                else f"{kind}/{relative.parts[0]}"
            )
            if relative.suffix in (".part", ".incomplete"):
                label += " (partial)"
            group = groups.setdefault(label, dict(files=0, bytes=0))
            group["files"] += 1
            group["bytes"] += size
        if plan:
            plans[kind] = (root, plan)
    report = dict(
        groups=groups,
        notes=notes,
        token=digest.hexdigest(),
        files=sum(g["files"] for g in groups.values()),
        bytes=sum(g["bytes"] for g in groups.values()),
    )
    if confirm is None:
        return report
    if confirm != report["token"] or busy():
        return {"skipped": "Cache or worker activity changed. Preview again."}
    removed = total = 0
    try:
        for kind, (root, plan) in plans.items():
            for relative, fd, identity, size in files(root, kind):
                if plan.get(relative) != identity:
                    continue
                os.unlink(relative.name, dir_fd=fd)
                removed += 1
                total += size
    except OSError:
        report["error"] = (
            "Deletion interrupted. Check permissions and preview again."
        )
    if removed != report["files"]:
        report.setdefault("error", "Some files changed. Preview again.")
    report.update(removed=removed, removed_bytes=total)
    return report


if __name__ == "__main__":
    request = json.load(sys.stdin)
    print(json.dumps(clean(request.get("confirm"))))
