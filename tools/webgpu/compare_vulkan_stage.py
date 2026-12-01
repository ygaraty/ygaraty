"""Compare a packed Vulkan stage against the JavaScript recorder."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from ygaraty.compiler import packed_matvec, packed_stage


def digest(obj):
    serialized = json.dumps(
        obj, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(serialized).hexdigest()


def compare(bundle, stage_index=0):
    data = json.loads(bundle.read_bytes())
    stage = data["stages"][stage_index]
    if not packed_stage.supports(stage, len(data["stages"])):
        raise ValueError("Unsupported packed Vulkan stage")
    manifest = stage["manifest"]
    options = packed_matvec.pruned_qwen_kernels(
        manifest, attention_group=True, prefill_gate_up=True, prefill_down=True
    )
    fixture = bundle.parent / data["test_files"][data["selftest"]["f16"]]
    image = packed_stage.compile_stage(
        data, manifest, options, fixture.stat().st_size, stage_index
    )
    recorder = (
        Path(__file__).resolve().parents[2]
        / "ygaraty/backends/native/agent/compile.mjs"
    )
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "oracle.json"
        subprocess.run(
            ["node", recorder, bundle, target, str(stage_index)],
            input=json.dumps(options),
            text=True,
            check=True,
        )
        reference = json.loads(target.read_bytes())
    actual = image.pop("programs")
    expected = reference.pop("programs")
    if image != reference:
        raise ValueError(
            "Stage resources, admission programs or bindings differ"
        )
    results = []
    for n, (program, oracle) in enumerate(
        zip(actual, expected, strict=True), 1
    ):
        if program != oracle:
            raise ValueError(f"Program for batch size {n} differs")
        results.append(
            dict(
                tokens=n,
                submissions=len(program),
                dispatches=sum(len(b["commands"]) for b in program),
                sha256=digest(program),
            )
        )
    return dict(
        resources_sha256=digest(image),
        shaders=len(image["shaders"]),
        bindings=len(image["bindings"]),
        buffers=len(image["buffers"]),
        admission_matrices=len(image["tests"]),
        programs=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--stage", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(compare(args.bundle, args.stage), indent=2))
