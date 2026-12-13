"""Peak additional disk use for transfers and GGUF preparation."""

import shutil
from pathlib import Path


def preparation_bytes(weights, workspace):
    if not workspace or (Path(workspace) / "bootstrap.json").is_file():
        return 0
    return fresh_bundle_bytes(weights)


def fresh_bundle_bytes(weights):
    # Bundle pieces plus allowance for metadata, self-tests and scratch files.
    return weights + max(128 << 20, weights // 10)


def check_space(*allocations):
    """Combine cache and workspace when they share the same filesystem."""
    volumes = {}
    for path, size in allocations:
        if not size:
            continue
        root = Path(path).resolve()
        while not root.exists() and root != root.parent:
            root = root.parent
        device = root.stat().st_dev
        target, used = volumes.get(device, (root, 0))
        volumes[device] = target, used + size
    for target, required in volumes.values():
        free = shutil.disk_usage(target).free
        if required > free:
            raise ValueError(
                f"Insufficient disk space on {target}. Estimated {required / 2**30:.2f} GiB "
                f"needed, {free / 2**30:.2f} GiB free. Free space or choose another "
                "YGARATY_HF_CACHE_DIR or --workspace."
            )
