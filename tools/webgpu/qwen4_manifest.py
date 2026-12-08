"""Write a Qwen4 probe manifest with local paths, without model bytes.

Usage: python tools/webgpu/qwen4_manifest.py FIRST_SHARD.gguf manifest.json
The source GGUF must already exist locally. No remote model code is executed.
"""

import argparse
import json
from pathlib import Path

from ygaraty.backends.webgpu.checkpoints.qwen4_gguf import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with Model(args.model) as model:
        data = model.manifest()
        args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
