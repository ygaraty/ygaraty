"""Combine the production Tape shader and the research kernel for runtime compilation."""
from pathlib import Path
import sys

native = Path(sys.argv[1])
stage = (native / "qwen4_metal_stage.metal").read_text()
for name in ("qwen4_metal_moe.metal", "qwen4_metal_iq_tables.h"):
    stage = stage.replace(f'#include "{name}"', (native / name).read_text())
Path("bench.metal").write_text(stage + "\n" + Path("projection.metal").read_text())
