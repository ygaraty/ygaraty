"""Link a packed Vulkan stage against portable, ahead-of-time SPIR-V modules."""

import gzip
import hashlib
import json
from pathlib import Path

LIBRARY = Path(__file__).with_name("qwen9b_spirv.json.gz")
CONVERSION = Path(__file__).with_name("qwen9b_wgsl") / "conversion.wgsl"
REFERENCE_PAIRS = 131072


def source_key(source):
    return hashlib.sha256(source.encode()).hexdigest()


def link(image):
    with gzip.open(LIBRARY, "rt", encoding="utf-8") as file:
        library = json.load(file)
    template = CONVERSION.read_text()
    pairs = image["f16"]["bytes"] // 8
    conversion = template.replace("{{pairs}}", str(pairs))
    modules = []
    for source in image["shaders"]:
        key = source_key(template if source == conversion else source)
        try:
            module = library["modules"][key]
        except KeyError:
            raise ValueError(
                f"No packaged SPIR-V for WGSL {key}. "
                "Regenerate the kernel library."
            ) from None
        if source == conversion:
            # One literal bounds the FP16 admission dispatch for this fixture.
            module["spirv"][library["pairs_word"]] = pairs
        modules.append(module)
    image.update(target="vulkan", shaders=modules)
