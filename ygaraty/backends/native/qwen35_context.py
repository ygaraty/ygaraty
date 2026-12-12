"""One-worker Metal context extensions for measured Q4_K_M public bundles."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

WINDOW = 32768
# Fingerprint covers the stage geometry, tensor layout and every named weight piece.
# Add entries only after the near-full checks in research/qwen35-32k-metal.md pass.
VERIFIED = {
    "qwen3.5-9b": "9700bb5548eac3c0e7a0ec2eb05530e2d363d9f49322b39d8bbb267f91982e2e",
    "s5-nano": "49924e85753a1e381a2c5c02ec47a157354d193bfeeb62dd5685ec90bc63f9fc",
    "qwen3.5-0.8b": "075bc902bc45b5fc70ce39a190e8b3af14d545154dbea367abb193eb531eae57",
}


def stage_identity(manifest, pieces):
    # Early S5 and 9B bundles omit these standard head counts. The engine
    # recompiles the execution plan on admission, so it is outside this hash.
    geometry = {"attention_heads": 16, "attention_kv_heads": 4,
                "linear_k_heads": 16, "linear_v_heads": 32, **manifest["config"]}
    descriptors = {key: manifest[key] for key in ("embed", "head", "layers")}
    wire = json.dumps([geometry, descriptors, pieces], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def extended_manifest(data, model):
    if len(data["stages"]) != 1:
        raise ValueError("The extended Metal window requires a single full-model stage")
    stage = data["stages"][0]
    pieces = {key: [item["length"], item["sha256"]] for key, item in data["files"].items()}
    if stage_identity(stage["manifest"], pieces) != VERIFIED[model]:
        raise ValueError("Published weights or stage changed since 32K Metal verification")
    # Keep the publisher's manifest and cache receipt intact. Piece paths
    # remain relative to the same directory in the locally derived manifest.
    return {**data, "options": {**data["options"], "capacity": WINDOW},
            "stages": [{**stage, "fixture": {**stage["fixture"], "max_positions": WINDOW,
                                            "metal_tape_only": True}}]}


def write_extended_manifest(bundle, model):
    data = extended_manifest(json.loads(bundle.read_bytes()), model)
    destination = bundle.with_name("bundle-metal-32768.json")
    tmp = NamedTemporaryFile(mode="w", dir=bundle.parent, delete=False)
    pending = Path(tmp.name)
    try:
        with tmp:
            json.dump(data, tmp)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination
