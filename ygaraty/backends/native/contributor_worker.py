"""Private pipe protocol for bundle-piece loading and resident contributor execution."""
from contextlib import ExitStack
import hashlib
import json
import os
import platform
import signal
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from .qwen_model import QwenModelStage, VOCAB, WIDTH


def exact(pipe, n):
    data = pipe.read(n)
    if len(data) != n:
        raise EOFError("Incomplete stage request")
    return data


def receive_bundle(pipe, root):
    length, = struct.unpack("<I",exact(pipe,4))
    if not 0 < length < 4*1024**2:
        raise ValueError("Invalid stage descriptor size")
    request = json.loads(exact(pipe,length))
    m, first, end, cap = (request[k] for k in ("manifest","first","end","context"))
    if not (0 <= first < end <= 24 and 2 <= cap <= 4096 and
            [l["index"] for l in m["layers"]] == list(range(first,end))):
        raise ValueError("Invalid Qwen contributor stage")
    if m["config"]["hidden"] != WIDTH or m["config"]["layers"] != 24:
        raise ValueError("Unsupported Qwen geometry")
    files, unique, total = {}, {}, 0
    for name, digest, size in request["pieces"]:
        if name in files or not isinstance(size,int) or not 0 < size <= 256*1024**2:
            raise ValueError("Invalid tensor record")
        if digest not in unique:
            total += size
            if total > 5*1024**3:
                raise ValueError("Assignment exceeds Qwen model size")
            filename = str(len(unique))+".bin"
            sha = hashlib.sha256()
            with (root/filename).open("wb") as out:
                remaining = size
                while remaining:
                    chunk = exact(pipe,min(remaining,1024**2))
                    sha.update(chunk)
                    out.write(chunk)
                    remaining -= len(chunk)
            if sha.hexdigest() != digest:
                raise ValueError("Invalid tensor digest")
            unique[digest] = dict(path=filename,offset=0,length=size,sha256=digest)
        if unique[digest]["length"] != size:
            raise ValueError("Invalid alias extent")
        files[name] = unique[digest]
    path = root/"bundle.json"
    path.write_text(json.dumps(dict(stages=[dict(manifest=m)],files=files)))
    return path, first, end, cap, request.get("report_backend") is True


def build_metal(path):
    src = Path(__file__).parent
    subprocess.run(["clang","-O3","-fobjc-arc","-dynamiclib",*(src/(n+".m") for n in
                   ("attention_layer","delta_layer","qwen_model")),"-framework","Foundation","-framework","Metal",
                   "-o",path],check=True)


def main():
    def stop(signum, frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    pipe, out = sys.stdin.buffer, sys.stdout.buffer
    with tempfile.TemporaryDirectory(prefix="ygaraty-runtime-") as runtime:
        library = Path(runtime)/"model.dylib"
        if platform.system() == "Darwin":
            build_metal(library)
        while serve_assignment(pipe, out, library):
            pass


def serve_assignment(pipe, out, library):
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ygaraty-stage-")))
        bundle, first, end, capacity, report_backend = receive_bundle(pipe,root)
        if platform.system() == "Darwin":
            stage = stack.enter_context(QwenModelStage(bundle,library,first,end,capacity))
            backend = "Metal"
        elif os.getenv("YGARATY_NATIVE_BACKEND") == "radeon":
            from .opencl_stage import OpenCLStage
            stage = OpenCLStage(bundle, first, end, capacity)
            d = stage.device
            backend = f"OpenCL {d.platform.name} / {d.name} ({d.driver_version})"
        else:
            from .array_stage import ArrayStage
            try:
                import cupy as xp
            except ImportError:
                xp = np
            stage = ArrayStage(bundle,first,end,capacity,xp)
            backend = "NumPy CPU" if xp is np else "CuPy CUDA"
        print(f"Ygaraty {backend}, Qwen layers [{first},{end})",file=sys.stderr,flush=True)
        if report_backend:
            name = backend.split(" ", 1)[0] if backend.startswith("OpenCL ") else backend
            encoded = name.encode("ascii")
            out.write(b"typed 1024 24\n" + bytes([len(encoded)]) + encoded)
        else:
            out.write(b"batch 1024 24\n")
        out.flush()
        while op := pipe.read(1):
            if op == b"A":
                return True
            if op == b"R":
                stage.reset()
                out.write(b"R")
            else:
                if op not in (b"E",b"L",b"P",b"F"):
                    raise ValueError("Invalid stage command")
                count = struct.unpack("<I",exact(pipe,4))[0] if op in (b"E",b"P") else 1
                if not 1 <= count <= min(64,capacity-stage.position):
                    raise ValueError("Invalid stage input length")
                if first == 0:
                    data = np.frombuffer(exact(pipe,4*count),"<u4")
                    if np.any(data >= VOCAB):
                        raise ValueError("Invalid token ID")
                else:
                    data = np.frombuffer(exact(pipe,4*count*WIDTH),"<f4").reshape(count,WIDTH)
                emit = op in (b"L",b"E")
                result,_ = stage.forward(data,emit)
                if end < 24:
                    out.write(result.astype("<f4",copy=False).tobytes())
                elif emit:
                    out.write(struct.pack("<I",int(result.argmax())))
                else:
                    out.write(b"F")
            out.flush()


if __name__ == "__main__":
    main()
