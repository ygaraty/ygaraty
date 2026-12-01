"""Assemble and validate the contributor kernel library with SPIRV-Tools."""

import argparse
import gzip
import json
import struct
import subprocess
import tempfile
from pathlib import Path

from ygaraty.compiler.vulkan_library import LIBRARY, REFERENCE_PAIRS

SOURCES = Path(__file__).resolve().parents[1] / "vulkan/shaders"


def build():
    index = json.loads((SOURCES / "index.json").read_bytes())
    modules = {}
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "kernel.spv"
        for name, descriptor in index.items():
            source = SOURCES / (name + ".spvasm")
            subprocess.run(
                [
                    "spirv-as",
                    "--target-env",
                    "spv1.0",
                    "--preserve-numeric-ids",
                    source,
                    "-o",
                    binary,
                ],
                check=True,
            )
            subprocess.run(
                ["spirv-val", "--target-env", "vulkan1.1", binary], check=True
            )
            code = binary.read_bytes()
            words = list(struct.unpack(f"<{len(code) // 4}I", code))
            # Retain the producer ID of the original module in its round trip.
            words[2] = descriptor["generator"]
            if name == "conversion":
                # Locate the unsigned bound for the FP16 admission shader.
                literals = []
                at = 5
                while at < len(words):
                    size, opcode = divmod(words[at], 65536)
                    if (
                        opcode == 43
                        and size == 4
                        and words[at + 3] == REFERENCE_PAIRS
                    ):
                        literals.append(at + 3)
                    at += size
                (pairs_word,) = literals
            modules[descriptor["wgsl_sha256"]] = dict(
                entry=descriptor["entry"],
                bindings=descriptor["bindings"],
                spirv=words,
            )
    return dict(pairs_word=pairs_word, modules=modules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LIBRARY)
    args = parser.parse_args()
    payload = json.dumps(
        build(), sort_keys=True, separators=(",", ":")
    ).encode()
    with (
        args.output.open("wb") as file,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=file, mtime=0
        ) as archive,
    ):
        archive.write(payload)
