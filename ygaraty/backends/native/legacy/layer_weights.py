"""Read and validate dense tensors from a local contributor bundle."""
import hashlib

import numpy as np


def load_weight(root, files, tensor, shape, bf16):
    kind = tensor["kind"]
    if tuple(tensor["shape"]) != shape or kind not in (
        ("F32", "BF16") if bf16 else ("F32",)
    ):
        raise ValueError(f"Unsupported tensor {tensor['name']}")
    width = 2 if kind == "BF16" else 4
    size = int(np.prod(shape)) * width
    record = files[tensor["file"]]
    if (tensor["row_bytes"] != shape[-1] * width
            or record["length"] != size or record["offset"] < 0):
        raise ValueError(f"Invalid tensor extent for {tensor['name']}")
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Tensor path outside bundle")
    with path.open("rb") as handle:
        handle.seek(record["offset"])
        data = handle.read(size)
    if len(data) != size or hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Tensor integrity check failed for {tensor['name']}")
    if kind == "BF16":
        return np.frombuffer(data, "<u2")
    values = np.frombuffer(data, "<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite weight in {tensor['name']}")
    if not bf16:
        return values
    bits = values.view("<u4")
    if np.any(bits & 65535):
        raise ValueError(f"Matrix contains non-BF16 values: {tensor['name']}")
    return (bits >> 16).astype("<u2")
