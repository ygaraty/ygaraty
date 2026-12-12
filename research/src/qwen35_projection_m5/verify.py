"""Verify every output and summarize the paired warm GPU measurements."""
import hashlib
import json
import math
import statistics
import sys
from array import array
from pathlib import Path


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def read(name):
    values = array("f")
    with open(name + ".bin", "rb") as stream:
        values.fromfile(stream, 512 * 12288)
        assert not stream.read(1)
    return values


def compare(output, target):
    squared = reference_squared = maximum = 0.0
    worst_row = 0.0
    for start in range(0, len(output), 12288):
        errors = norms = 0.0
        for a, b in zip(output[start:start+12288], target[start:start+12288]):
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError("nonfinite projection")
            delta = a - b
            errors += delta * delta
            norms += b * b
            maximum = max(maximum, abs(delta))
        worst_row = max(worst_row, math.sqrt(errors / norms))
        squared += errors
        reference_squared += norms
    return dict(relative_l2=math.sqrt(squared / reference_squared), worst_token_relative_l2=worst_row,
                max_abs=maximum, rmse=math.sqrt(squared / len(output)))


if __name__ == "__main__":
    tape, tensor, reference = map(read, ("gemv_Q4_K", "tensor_gate", "reference"))
    errors = {"tensor_vs_tape": compare(tensor, tape), "tensor_vs_llama": compare(tensor, reference),
              "tape_vs_llama": compare(tape, reference)}
    oracle = read("oracle")
    for name, result in (("tape", tape), ("tensor", tensor), ("llama", reference)):
        errors[name + "_vs_fp32"] = compare(result, oracle)
    names = ("tape", "tensor")
    trials = [dict(round=int(r), path=names[int(p)], gpu_ms=float(t))
              for r, p, t in (line.split() for line in Path("times.txt").read_text().splitlines())]
    median = {name: statistics.median(v["gpu_ms"] for v in trials if v["round"] >= 2 and v["path"] == name)
              for name in names}
    files = ("weights.bin","input.bin","reference.bin","input.ids","projection.metal",
             "qwen4_metal_stage.metal","qwen4_metal_moe.metal","qwen4_metal_iq_tables.h")
    print(json.dumps(dict(shape=Path("shape.txt").read_text().strip(), sha256={f: digest(Path(sys.argv[1]) / f if f.startswith("qwen4_metal") else f) for f in files},
                          errors=errors,trials=trials,median_ms=median,speedup=median["tape"]/median["tensor"]),indent=2))
    if any(v["worst_token_relative_l2"] > 0.002 for v in errors.values()):
        raise SystemExit("output tolerance exceeded")
