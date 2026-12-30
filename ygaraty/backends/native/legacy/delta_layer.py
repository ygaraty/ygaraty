"""Resident Qwen3.5-0.8B DeltaNet block for a local Ygaraty bundle on Metal."""
import ctypes as ct
import json
import threading
from pathlib import Path

from ygaraty.compiler.legacy_packed.delta_projections import render_delta_projections
from ygaraty.compiler.legacy_packed.gated_mlp import render_gate_up

from .layer_weights import load_weight

# Binding order shared with delta_layer.m. Matrices use BF16 storage.
_WEIGHTS = (
    ("attn_norm.weight", (1024,), False),
    ("attn_qkv.weight", (6144, 1024), True),
    ("attn_gate.weight", (2048, 1024), True),
    ("ssm_alpha.weight", (16, 1024), True),
    ("ssm_beta.weight", (16, 1024), True),
    ("ssm_conv1d.weight", (6144, 4), False),
    ("ssm_a", (16,), False),
    ("ssm_dt.bias", (16,), False),
    ("ssm_norm.weight", (128,), False),
    ("ssm_out.weight", (1024, 2048), True),
    ("post_attention_norm.weight", (1024,), False),
    ("ffn_gate.weight", (3584, 1024), True),
    ("ffn_up.weight", (3584, 1024), True),
    ("ffn_down.weight", (1024, 3584), True),
)


def _library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    ptr = ct.c_void_p
    signatures = {
        "open": (ptr, [ct.c_char_p, ct.c_char_p, ct.c_size_t]),
        "weight": (ct.c_bool, [ptr, ct.c_uint, ptr, ct.c_size_t]),
        "reset": (None, [ptr]),
        "close": (None, [ptr]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(lib, "delta_" + name)
        fn.restype, fn.argtypes = result, args
    return lib


class DeltaNetLayer:
    """Load and own the layer resources used by the Qwen model stage."""

    def __init__(self, bundle, layer_index, library):
        path = Path(bundle).resolve()
        document = json.loads(path.read_text())
        matches = [(s["manifest"]["config"], layer) for s in document["stages"]
                   for layer in s["manifest"]["layers"] if layer["index"] == layer_index]
        if len(matches) != 1 or matches[0][1]["type"] != "linear":
            raise ValueError("Expected one assigned DeltaNet layer")
        config, layer = matches[0]
        if tuple(config[k] for k in ("hidden", "intermediate", "linear_k_heads",
                                     "linear_v_heads")) != (1024, 3584, 16, 16):
            raise ValueError("Unsupported DeltaNet geometry")
        source = "\n".join([Path(__file__).with_name("layer_common.metal").read_text(),
                            Path(__file__).with_suffix(".metal").read_text(),
                            render_delta_projections(), render_gate_up(1024, 3584)])
        self._lib = _library(library)
        self._lock = threading.Lock()
        error = ct.create_string_buffer(2048)
        self._handle = self._lib.delta_open(source.encode(), error, len(error))
        if not self._handle:
            raise RuntimeError(error.value.decode())
        try:
            for index, (name, shape, bf16) in enumerate(_WEIGHTS):
                data = load_weight(path.parent, document["files"], layer["tensors"][name], shape, bf16)
                if not self._lib.delta_weight(self._handle, index, data.ctypes.data, data.nbytes):
                    raise RuntimeError(f"Could not allocate {name} on Metal")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.delta_close(self._handle)
                self._handle = None

    def _active(self):
        if not self._handle:
            raise RuntimeError("Layer closed")
        return self._handle

    def reset(self):
        with self._lock:
            self._lib.delta_reset(self._active())
