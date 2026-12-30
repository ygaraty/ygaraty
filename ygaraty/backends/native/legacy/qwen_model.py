"""Bundle-backed Metal execution for any contiguous Qwen3.5-0.8B layer range."""
import ctypes as ct
from contextlib import ExitStack
import json
from pathlib import Path
import threading

import numpy as np

from ygaraty.compiler.legacy_packed.vocab_head import render_vocab_head
from .attention_layer import AttentionLayer
from .delta_layer import DeltaNetLayer
from .layer_weights import load_weight

WIDTH, VOCAB, LAYERS = 1024, 248320, 24


def endpoints(bundle, first, end):
    doc = json.loads(bundle.read_text())
    manifests = [s["manifest"] for s in doc["stages"]]
    embed = next((m["embed"] for m in manifests if m.get("embed")), None) if first == 0 else None
    head = next((m["head"] for m in manifests if m.get("head")), None) if end == LAYERS else None
    if first == 0 and not embed or end == LAYERS and (
            not head or head.get("vocab") != VOCAB or not head.get("shared_embedding")):
        raise ValueError("Expected Qwen3.5-0.8B embedding and tied vocabulary head")
    if embed and head:
        def layout(chunks):
            return [(t["first"], t["kind"], t["shape"], doc["files"][t["file"]]["sha256"]) for t in chunks]
        if layout(embed["chunks"]) != layout(head["chunks"]):
            raise ValueError("Tied vocabulary tables differ")
    return doc, embed, head


def vocabulary_chunks(root, files, table):
    first = 0
    for t in table["chunks"]:
        n, width = t["shape"]
        if width != WIDTH or n <= 0 or first != t["first"] or first+n > VOCAB:
            raise ValueError("Invalid vocabulary chunk")
        data = load_weight(root, files, dict(t, name=t["file"]), (n, WIDTH), True)
        yield first, data
        first += n
    if first != VOCAB:
        raise ValueError("Incomplete vocabulary table")


class QwenModelStage:
    def __init__(self, bundle, library, first=0, end=LAYERS, context_length=256):
        if not 0 <= first < end <= LAYERS or not 1 <= context_length <= 262144:
            raise ValueError("Invalid stage interval or context")
        self.first, self.end, self.capacity = first, end, context_length
        self.position = 0
        self._lock = threading.Lock()
        path = Path(bundle).resolve()
        doc, embed, head = endpoints(path, first, end)
        lib = self._lib = ct.CDLL(str(Path(library).resolve()))
        ptr = ct.c_void_p
        for name, restype, args in (
            ("open", ptr, [ct.c_char_p, ct.c_uint, ct.c_uint, ct.c_char_p, ct.c_size_t]),
            ("upload", ct.c_bool, [ptr, ct.c_int, ptr, ct.c_size_t]),
            ("run", ct.c_bool, [ptr, ct.POINTER(ptr), ptr, ct.c_uint, ct.c_bool, ptr, ct.POINTER(ct.c_double)]),
            ("close", None, [ptr]),
        ):
            fn = getattr(lib, "model_stage_"+name)
            fn.restype, fn.argtypes = restype, args
        directory = Path(__file__).parent
        source = "\n".join([(directory/"layer_common.metal").read_text(),
                            (directory/"qwen_model.metal").read_text(), render_vocab_head(WIDTH, VOCAB)])
        error = ct.create_string_buffer(2048)
        with ExitStack() as stack:
            self._stage = lib.model_stage_open(source.encode(), first, end, error, len(error))
            if not self._stage:
                raise RuntimeError(error.value.decode())
            stack.callback(lib.model_stage_close, self._stage)
            def upload(offset, data):
                if not lib.model_stage_upload(self._stage, offset, data.ctypes.data, data.nbytes):
                    raise RuntimeError("Metal vocabulary upload failed")
            if embed or head:
                for offset, data in vocabulary_chunks(path.parent, doc["files"], embed or head):
                    upload(offset, data)
            if head:
                upload(-1, load_weight(path.parent, doc["files"], head["norm"], (WIDTH,), False))
            self._layers = [stack.enter_context(
                AttentionLayer(path, i, library, context_length) if i%4 == 3 else DeltaNetLayer(path, i, library)
            ) for i in range(first, end)]
            self._handles = (ptr * len(self._layers))(*(l._active() for l in self._layers))
            self._resources = stack.pop_all()

    def forward(self, data, emit=True):
        data = np.asarray(data)
        if self.first == 0:
            if data.ndim != 1 or data.dtype.kind not in "iu" or np.any(data < 0) or np.any(data >= VOCAB):
                raise ValueError("Expected in-vocabulary integer IDs")
            data = np.ascontiguousarray(data, dtype=np.uint32)
        else:
            if data.ndim != 2 or data.shape[1] != WIDTH:
                raise ValueError("Expected stage input of width 1024")
            data = np.ascontiguousarray(data, dtype=np.float32)
        if not 1 <= len(data) <= 64:
            raise ValueError("Expected 1–64 positions per call")
        with self._lock:
            if not self._stage:
                raise RuntimeError("Stage closed")
            if self.position + len(data) > self.capacity:
                raise ValueError("Stage context exhausted")
            output = np.empty((len(data), WIDTH) if self.end < LAYERS else (VOCAB if emit else 0,), np.float32)
            elapsed = ct.c_double()
            if not self._lib.model_stage_run(self._stage, self._handles, data.ctypes.data, len(data),
                                             emit, output.ctypes.data, ct.byref(elapsed)):
                self._resources.close()
                self._stage = None
                raise RuntimeError("Metal submission failed; stage closed")
            self.position += len(data)
            return output, elapsed.value

    def reset(self):
        with self._lock:
            for layer in self._layers:
                layer.reset()
            self.position = 0

    def close(self):
        with self._lock:
            self._resources.close()
            self._stage = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
