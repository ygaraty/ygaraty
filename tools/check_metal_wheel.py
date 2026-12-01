"""Check packed Metal sources and binding metadata in an installed wheel."""

import json

from ygaraty.compiler.packed_metal import KERNELS, simd_kernel


if __name__ == "__main__":
    index = json.loads((KERNELS / "index.json").read_bytes())
    assert len(index) == 33
    for module in index.values():
        source = (KERNELS / module["file"]).read_text()
        assert module["entry"] + "(" in source
        assert all(size > 0 for size in module["threads"])
    for name in (
        "gate-up",
        "down",
        "delta",
        "delta-out",
        "s5_q4_gate_up",
        "s5_q6_head",
        "s5_down_q6_k",
        "s5_down_q4_k",
    ):
        assert simd_kernel(name)["source"]
