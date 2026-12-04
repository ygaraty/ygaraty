"""Generate the deterministic Qwen4 checkpoint from a repo checkout."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "tests/webgpu/fixtures/qwen4/generate.py"
        ),
        run_name="__main__",
    )
