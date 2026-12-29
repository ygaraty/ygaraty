"""Link manifest dispatch programs to MSL compiled by the contributor's Metal device."""

import hashlib
import json
from pathlib import Path

KERNELS = Path(__file__).resolve().parent.parent / "stage_ir" / "metal_kernels"
CONVERSION = Path(__file__).with_name("qwen9b_wgsl") / "conversion.wgsl"


def simd_kernel(name):
    if name in {"down", "delta-out"}:
        entry, blocks = (
            ("q4_down_12288", 384)
            if name == "down"
            else ("q4_delta_out_4096", 128)
        )
        source = (
            (KERNELS / "decode_down.metal")
            .read_text()
            .replace("BLOCK_COUNT", str(blocks))
            .replace("KERNEL_NAME", entry)
        )
    elif name in {"gate-up", "delta"}:
        entry, file = (
            ("q4_gate_up_4096", "decode_gate_up")
            if name == "gate-up"
            else ("q4_delta_shared_4096", "decode_delta")
        )
        comment = (
            "// Each SIMD group computes a row of both Q4_0 projections from the same activation.\n"
            if name == "gate-up"
            else ""
        )
        source = (
            "#include <metal_stdlib>\nusing namespace metal;\n\n"
            + comment
            + (KERNELS / "q4_block_dot.metal").read_text()
            + "\n"
            + (KERNELS / (file + ".metal")).read_text()
        )
    elif name in {"s5_down_q6_k", "s5_down_q4_k"}:
        entry = name
        source = (
            f"#define S5_Q6 {int(name.endswith('q6_k'))}\n#define S5_DOWN_ENTRY {entry}\n"
            + (KERNELS / "decode_s5_down.metal").read_text()
        )
    else:
        file = {
            "s5_q6_head": "decode_s5_head",
            "s5_q4_gate_up": "decode_s5_gate_up",
        }[name]
        entry, source = name, (KERNELS / (file + ".metal")).read_text()
    return dict(
        entry=entry, source=source, threads=[128, 1, 1], sizes=[], scratch=[]
    )


def link(image, overrides):
    index = json.loads((KERNELS / "index.json").read_bytes())
    template = CONVERSION.read_text()
    pairs = str(image["f16"]["bytes"] // 8)
    conversion = template.replace("{{pairs}}", pairs)
    modules = []
    for source in image["shaders"]:
        if source in overrides or source.startswith("s5_"):
            modules.append(simd_kernel(overrides.get(source, source)))
            continue
        key = hashlib.sha256(
            (template if source == conversion else source).encode()
        ).hexdigest()
        if key not in index:
            raise ValueError(f"No native Metal kernel for stage shader {key}")
        module = index[key].copy()
        msl = (KERNELS / module.pop("file")).read_text()
        module["source"] = (
            msl.replace("{{pairs}}", pairs) if source == conversion else msl
        )
        modules.append(module)
    image["shaders"] = modules
    image["target"] = (
        "metal-packed-s5"
        if image["manifest"]["config"]["hidden"] == 2560
        else "metal-packed-9b"
    )
