"""Prepare a whole-model direct Metal image for the standalone 0.8B contributor."""
from math import prod
from pathlib import Path

from . import attention_layer, delta_layer
from .qwen_model import endpoints, WIDTH, VOCAB
from ygaraty.compiler.legacy_packed.gated_mlp import render_gate_up
from ygaraty.compiler.legacy_packed.vocab_head import render_vocab_head
from ygaraty.compiler.legacy_packed.delta_projections import render_delta_projections


def prepare(path):
    doc, embed, head = endpoints(path, 0, 24)
    stage, = doc["stages"]
    m, fixture = stage["manifest"], stage["fixture"]
    config = m["config"]
    if [config[k] for k in ("layers", "hidden", "intermediate", "attention_heads", "attention_kv_heads",
                            "linear_k_heads", "linear_v_heads")] != [24, WIDTH, 3584, 8, 2, 16, 16]:
        raise ValueError("Expected Qwen3.5-0.8B geometry")
    if not (1 <= fixture["max_tokens"] <= 64 and 1 <= fixture["max_positions"] <= 4096
            and fixture["kv"] == "f16"):
        raise ValueError("Unsupported direct Metal chunk, context or KV format")
    files = {}
    uploads = []

    def tensor(t, shape, packed, layer, slot):
        kind = t["kind"]
        record = doc["files"][t["file"]]
        width = 2 if kind == "BF16" else 4
        if (tuple(t["shape"]) != shape or kind not in (("F32", "BF16") if packed else ("F32",))
                or t["row_bytes"] != shape[-1]*width or record["length"] != prod(shape)*width):
            raise ValueError(f"Unsupported Metal tensor {t['file']}")
        files[t["file"]] = {k: record[k] for k in ("length", "sha256")}
        uploads.append([t["file"], layer, slot, packed and kind == "F32"])

    start = 0
    for t in embed["chunks"]:
        rows = t["shape"][0]
        if rows <= 0 or t["first"] != start:
            raise ValueError("Invalid embedding chunk sequence")
        tensor(t, (rows, WIDTH), True, 24, start)
        start += rows
    if start != VOCAB:
        raise ValueError("Incomplete embedding")
    tensor(head["norm"], (WIDTH,), False, 25, 0)
    if len(m["layers"]) != 24:
        raise ValueError("Expected all 24 blocks")
    for i, layer in enumerate(m["layers"]):
        full = i % 4 == 3
        if layer["index"] != i or layer["type"] != ("full" if full else "linear"):
            raise ValueError("Unexpected layer order")
        weights = attention_layer._WEIGHTS if full else delta_layer._WEIGHTS
        for slot, (name, shape, packed) in enumerate(weights):
            tensor(layer["tensors"][name], shape, packed, i, slot)
    root = Path(__file__).parent
    common = (root / "layer_common.metal").read_text()
    gate = render_gate_up(WIDTH, 3584)
    def source(name, *generated):
        return "\n".join([common, (root / (name+".metal")).read_text(), *generated])
    return dict(format=1, target="metal-qwen35-08b", gpu_argmax=True, manifest=m, files=files, uploads=uploads,
                capacity=fixture["max_positions"], max_tokens=fixture["max_tokens"], vocab=VOCAB,
                cases=doc["selftest"]["cases"], f16=doc["selftest"]["f16"],
                model=source("qwen_model", render_vocab_head(WIDTH, VOCAB)),
                attention=source("attention_layer", gate), delta=source("delta_layer", render_delta_projections(), gate))
