"""Typed Python DSL for declarative Ygaraty models (1-to-1 with JSON/TOML recipes).

Every object in this module is a lightweight, immutable specification dataclass
that serializes cleanly to the declarative JSON/TOML schema and compiles directly
onto a ``ShapeTape`` via ``ygaraty.compiler.graph.declarative``.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ygaraty.compiler.graph.declarative import (
    CompiledDeclarativeTape,
    build_shape_tape_from_spec,
    init_weights_from_tape,
    lower_shape_tape_to_step_plan,
)

_VALID_ACTIVATIONS = frozenset({"relu", "silu", "sigmoid", "tanh", "softmax"})


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Input:
    """Declared input tensor shape and dtype."""

    shape: tuple[int, ...]
    dtype: str = "float32"

    def __post_init__(self) -> None:
        shape = tuple(int(d) for d in self.shape)
        if not shape or any(d < 1 for d in shape):
            raise ValueError(f"Input shape must be positive integers, got {self.shape!r}")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "dtype", str(self.dtype))

    def to_dict(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "shape": list(self.shape)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Input:
        return cls(
            shape=tuple(int(d) for d in data["shape"]),
            dtype=str(data.get("dtype", "float32")),
        )


# ---------------------------------------------------------------------------
# Layers & Combinators
# ---------------------------------------------------------------------------


class LayerSpec:
    """Base class for all declarative layer and block specifications."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


def _attach_wires(
    d: dict[str, Any],
    wire_in: str | tuple[str, ...] | None,
    wire_out: str | None,
) -> dict[str, Any]:
    if wire_in is not None:
        d["in"] = list(wire_in) if isinstance(wire_in, tuple) else wire_in
    if wire_out is not None:
        d["as"] = wire_out
    return d


def _extract_wire_in(data: Mapping[str, Any]) -> str | None:
    raw = data.get("in", data.get("inputs"))
    return str(raw) if isinstance(raw, str) else None


def _extract_wire_out(data: Mapping[str, Any], *, is_linear: bool = False) -> str | None:
    alias = data.get("as")
    if alias is None and not is_linear and isinstance(data.get("out"), str):
        alias = data["out"]
    return str(alias) if alias is not None else None


@dataclass(frozen=True)
class Embedding(LayerSpec):
    vocab: int
    dim: int
    input: str = "tokens"
    name: str | None = None
    padding_idx: int | None = None
    tie: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        if int(self.vocab) < 1 or int(self.dim) < 1:
            raise ValueError("Embedding vocab and dim must be positive integers")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "op": "embedding",
            "input": self.input,
            "vocab": int(self.vocab),
            "dim": int(self.dim),
        }
        if self.name is not None:
            d["name"] = self.name
        if self.padding_idx is not None:
            d["padding_idx"] = int(self.padding_idx)
        if self.tie is not None:
            d["tie"] = self.tie
        return _attach_wires(d, None, self.wire_out)


@dataclass(frozen=True)
class Linear(LayerSpec):
    out: int
    bias: bool = True
    name: str | None = None
    tie: str | None = None
    wire_in: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        if int(self.out) < 1:
            raise ValueError("Linear out dimension must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "linear", "out": int(self.out), "bias": bool(self.bias)}
        if self.name is not None:
            d["name"] = self.name
        if self.tie is not None:
            d["tie"] = self.tie
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class LayerNorm(LayerSpec):
    eps: float = 1e-5
    name: str | None = None
    wire_in: str | None = None
    wire_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "layer_norm", "eps": float(self.eps)}
        if self.name is not None:
            d["name"] = self.name
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class RMSNorm(LayerSpec):
    eps: float = 1e-5
    name: str | None = None
    wire_in: str | None = None
    wire_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "rms_norm", "eps": float(self.eps)}
        if self.name is not None:
            d["name"] = self.name
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class RoPE(LayerSpec):
    head_dim: int | None = None
    heads: int | None = None
    seq_len: int | None = None
    theta: float = 10000.0
    wire_in: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        if self.head_dim is None and self.heads is None:
            raise ValueError("RoPE requires either head_dim or heads")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "rope", "theta": float(self.theta)}
        if self.head_dim is not None:
            d["head_dim"] = int(self.head_dim)
        if self.heads is not None:
            d["heads"] = int(self.heads)
        if self.seq_len is not None:
            d["seq_len"] = int(self.seq_len)
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class CausalMHA(LayerSpec):
    heads: int
    kv_heads: int | None = None
    rope_theta: float | None = None
    dropout: float = 0.0
    seq_len: int | None = None
    name: str | None = None
    wire_in: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        if int(self.heads) < 1:
            raise ValueError("CausalMHA heads must be a positive integer")
        if self.kv_heads is not None:
            kvh = int(self.kv_heads)
            if kvh < 1 or int(self.heads) % kvh != 0:
                raise ValueError(
                    f"CausalMHA heads ({self.heads}) must be divisible by kv_heads ({kvh})"
                )
        if self.rope_theta is not None and float(self.rope_theta) <= 0.0:
            raise ValueError(f"CausalMHA rope_theta must be positive, got {self.rope_theta}")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"CausalMHA dropout must be in [0, 1), got {self.dropout}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "mha_causal", "heads": int(self.heads)}
        if self.kv_heads is not None:
            d["kv_heads"] = int(self.kv_heads)
        if self.rope_theta is not None:
            d["rope_theta"] = float(self.rope_theta)
        if self.dropout:
            d["dropout"] = float(self.dropout)
        if self.seq_len is not None:
            d["seq_len"] = int(self.seq_len)
        if self.name is not None:
            d["name"] = self.name
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class CrossMHA(LayerSpec):
    heads: int
    kv_heads: int | None = None
    kv: str | None = None
    inputs: tuple[str, str] | None = None
    dropout: float = 0.0
    seq_len: int | None = None
    src_seq_len: int | None = None
    name: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        if int(self.heads) < 1:
            raise ValueError("CrossMHA heads must be a positive integer")
        if self.kv_heads is not None:
            kvh = int(self.kv_heads)
            if kvh < 1 or int(self.heads) % kvh != 0:
                raise ValueError(
                    f"CrossMHA heads ({self.heads}) must be divisible by kv_heads ({kvh})"
                )
        if self.inputs is not None:
            pair = tuple(str(x) for x in self.inputs)
            if len(pair) != 2:
                raise ValueError("CrossMHA inputs must be a 2-tuple (q_wire, kv_wire)")
            object.__setattr__(self, "inputs", pair)
        if self.inputs is None and self.kv is None:
            raise ValueError("CrossMHA requires either kv='enc_out' or inputs=('dec_h', 'enc_out')")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"CrossMHA dropout must be in [0, 1), got {self.dropout}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "mha_cross", "heads": int(self.heads)}
        if self.kv_heads is not None:
            d["kv_heads"] = int(self.kv_heads)
        if self.kv is not None:
            d["kv"] = self.kv
        if self.dropout:
            d["dropout"] = float(self.dropout)
        if self.seq_len is not None:
            d["seq_len"] = int(self.seq_len)
        if self.src_seq_len is not None:
            d["src_seq_len"] = int(self.src_seq_len)
        if self.name is not None:
            d["name"] = self.name
        return _attach_wires(d, self.inputs, self.wire_out)


@dataclass(frozen=True)
class Add(LayerSpec):
    inputs: tuple[str, ...]
    wire_out: str | None = None

    def __init__(self, inputs: Sequence[str], *, wire_out: str | None = None) -> None:
        items = tuple(str(x) for x in inputs)
        if len(items) < 2:
            raise ValueError("Add requires at least 2 input wire names")
        object.__setattr__(self, "inputs", items)
        object.__setattr__(self, "wire_out", wire_out)

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires({"op": "add"}, self.inputs, self.wire_out)


@dataclass(frozen=True)
class Mul(LayerSpec):
    inputs: tuple[str, ...]
    wire_out: str | None = None

    def __init__(self, inputs: Sequence[str], *, wire_out: str | None = None) -> None:
        items = tuple(str(x) for x in inputs)
        if len(items) < 2:
            raise ValueError("Mul requires at least 2 input wire names")
        object.__setattr__(self, "inputs", items)
        object.__setattr__(self, "wire_out", wire_out)

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires({"op": "mul"}, self.inputs, self.wire_out)


@dataclass(frozen=True)
class ConcatColumns(LayerSpec):
    inputs: tuple[str, ...]
    wire_out: str | None = None

    def __init__(self, inputs: Sequence[str], *, wire_out: str | None = None) -> None:
        items = tuple(str(x) for x in inputs)
        if len(items) < 2:
            raise ValueError("ConcatColumns requires at least 2 input wire names")
        object.__setattr__(self, "inputs", items)
        object.__setattr__(self, "wire_out", wire_out)

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires({"op": "concat_columns"}, self.inputs, self.wire_out)


@dataclass(frozen=True)
class Conv2d(LayerSpec):
    out_channels: int
    in_channels: int | None = None
    height: int | None = None
    width: int | None = None
    name: str | None = None
    wire_in: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        if int(self.out_channels) < 1:
            raise ValueError("Conv2d out_channels must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "conv2d", "out_channels": int(self.out_channels)}
        if self.in_channels is not None:
            d["in_channels"] = int(self.in_channels)
        if self.height is not None:
            d["height"] = int(self.height)
        if self.width is not None:
            d["width"] = int(self.width)
        if self.name is not None:
            d["name"] = self.name
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class MaxPool2d(LayerSpec):
    channels: int | None = None
    height: int | None = None
    width: int | None = None
    name: str | None = None
    wire_in: str | None = None
    wire_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "maxpool2d"}
        if self.channels is not None:
            d["channels"] = int(self.channels)
        if self.height is not None:
            d["height"] = int(self.height)
        if self.width is not None:
            d["width"] = int(self.width)
        if self.name is not None:
            d["name"] = self.name
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class AvgPool2d(LayerSpec):
    channels: int | None = None
    height: int | None = None
    width: int | None = None
    name: str | None = None
    wire_in: str | None = None
    wire_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "avgpool2d"}
        if self.channels is not None:
            d["channels"] = int(self.channels)
        if self.height is not None:
            d["height"] = int(self.height)
        if self.width is not None:
            d["width"] = int(self.width)
        if self.name is not None:
            d["name"] = self.name
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class Activation(LayerSpec):
    kind: str
    wire_in: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        k = str(self.kind).strip().lower()
        if k not in _VALID_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {self.kind!r}; supported: {sorted(_VALID_ACTIVATIONS)}"
            )
        object.__setattr__(self, "kind", k)

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires({"op": self.kind}, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class Dropout(LayerSpec):
    prob: float
    tag: int | None = None
    seed: int = 1
    wire_in: str | None = None
    wire_out: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.prob) < 1.0:
            raise ValueError(f"Dropout prob must be in [0, 1), got {self.prob}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "dropout", "prob": float(self.prob)}
        if self.tag is not None:
            d["tag"] = int(self.tag)
        if self.seed != 1:
            d["seed"] = int(self.seed)
        return _attach_wires(d, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class Scale(LayerSpec):
    factor: float
    wire_in: str | None = None
    wire_out: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires({"op": "scale", "factor": float(self.factor)}, self.wire_in, self.wire_out)


@dataclass(frozen=True)
class StageBoundary(LayerSpec):
    """Explicit pipeline stage cut-point marker on a declarative ``ShapeTape``."""

    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "stage_boundary"}
        if self.name is not None:
            d["name"] = self.name
        return d


@dataclass(frozen=True)
class Residual(LayerSpec):
    layers: tuple[LayerSpec, ...]
    wire_in: str | None = None
    wire_out: str | None = None

    def __init__(
        self,
        layers: Sequence[LayerSpec],
        *,
        wire_in: str | None = None,
        wire_out: str | None = None,
    ) -> None:
        items = tuple(layers)
        if not items:
            raise ValueError("Residual block requires at least one layer")
        object.__setattr__(self, "layers", items)
        object.__setattr__(self, "wire_in", wire_in)
        object.__setattr__(self, "wire_out", wire_out)

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires(
            {
                "op": "residual",
                "layers": [layer.to_dict() for layer in self.layers],
            },
            self.wire_in,
            self.wire_out,
        )


@dataclass(frozen=True)
class Parallel(LayerSpec):
    branches: tuple[tuple[LayerSpec, ...], ...]
    merge: str = "add"
    wire_in: str | None = None
    wire_out: str | None = None

    def __init__(
        self,
        branches: Sequence[Sequence[LayerSpec]],
        *,
        merge: str = "add",
        wire_in: str | None = None,
        wire_out: str | None = None,
    ) -> None:
        norm = tuple(tuple(b) for b in branches)
        if len(norm) < 2 or any(not b for b in norm):
            raise ValueError("Parallel requires at least 2 non-empty branches")
        m = str(merge).strip().lower()
        if m not in ("add", "mul", "concat", "concat_columns"):
            raise ValueError(f"Unsupported Parallel merge {merge!r}; supported: add, mul, concat")
        object.__setattr__(self, "branches", norm)
        object.__setattr__(self, "merge", m)
        object.__setattr__(self, "wire_in", wire_in)
        object.__setattr__(self, "wire_out", wire_out)

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires(
            {
                "op": "parallel",
                "merge": self.merge,
                "branches": [[layer.to_dict() for layer in b] for b in self.branches],
            },
            self.wire_in,
            self.wire_out,
        )


@dataclass(frozen=True)
class Repeat(LayerSpec):
    count: int
    layers: tuple[LayerSpec, ...]
    prefix: str = "l"
    wire_in: str | None = None
    wire_out: str | None = None

    def __init__(
        self,
        count: int,
        layers: Sequence[LayerSpec],
        *,
        prefix: str = "l",
        wire_in: str | None = None,
        wire_out: str | None = None,
    ) -> None:
        if int(count) < 1:
            raise ValueError(f"Repeat count must be >= 1, got {count}")
        items = tuple(layers)
        if not items:
            raise ValueError("Repeat block requires at least one layer")
        object.__setattr__(self, "count", int(count))
        object.__setattr__(self, "layers", items)
        object.__setattr__(self, "prefix", str(prefix))
        object.__setattr__(self, "wire_in", wire_in)
        object.__setattr__(self, "wire_out", wire_out)

    def to_dict(self) -> dict[str, Any]:
        return _attach_wires(
            {
                "repeat": self.count,
                "prefix": self.prefix,
                "layers": [layer.to_dict() for layer in self.layers],
            },
            self.wire_in,
            self.wire_out,
        )


def layer_from_dict(data: Mapping[str, Any]) -> LayerSpec:
    """Deserialize a single declarative layer or block dict into a typed ``LayerSpec``."""
    w_in = _extract_wire_in(data)
    if "repeat" in data:
        return Repeat(
            count=int(data["repeat"]),
            layers=[layer_from_dict(sub) for sub in data["layers"]],
            prefix=str(data.get("prefix", "l")),
            wire_in=w_in,
            wire_out=_extract_wire_out(data),
        )

    op = str(data.get("op", "")).strip().lower()
    w_out = _extract_wire_out(data, is_linear=(op == "linear"))

    if op == "residual":
        return Residual(
            [layer_from_dict(sub) for sub in data["layers"]],
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "parallel":
        return Parallel(
            [[layer_from_dict(sub) for sub in branch] for branch in data["branches"]],
            merge=str(data.get("merge", "add")),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "embedding":
        return Embedding(
            vocab=int(data["vocab"]),
            dim=int(data["dim"]),
            input=str(data.get("input", "tokens")),
            name=data.get("name"),
            padding_idx=data.get("padding_idx"),
            tie=str(data["tie"]) if data.get("tie") is not None else None,
            wire_out=w_out,
        )
    if op == "linear":
        return Linear(
            out=int(data["out"]),
            bias=bool(data.get("bias", True)),
            name=data.get("name"),
            tie=str(data["tie"]) if data.get("tie") is not None else None,
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "layer_norm":
        return LayerNorm(
            eps=float(data.get("eps", data.get("epsilon", 1e-5))),
            name=data.get("name"),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "rms_norm":
        return RMSNorm(
            eps=float(data.get("eps", data.get("epsilon", 1e-5))),
            name=data.get("name"),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "rope":
        return RoPE(
            head_dim=int(data["head_dim"]) if data.get("head_dim") is not None else None,
            heads=int(data["heads"]) if data.get("heads") is not None else None,
            seq_len=int(data["seq_len"]) if data.get("seq_len") is not None else None,
            theta=float(data.get("theta", 10000.0)),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "mha_causal":
        return CausalMHA(
            heads=int(data["heads"]),
            kv_heads=int(data["kv_heads"]) if data.get("kv_heads") is not None else None,
            rope_theta=float(data["rope_theta"]) if data.get("rope_theta") is not None else None,
            dropout=float(data.get("dropout", 0.0)),
            seq_len=int(data["seq_len"]) if data.get("seq_len") is not None else None,
            name=data.get("name"),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "mha_cross":
        raw_ins = data.get("in", data.get("inputs"))
        pair = tuple(str(x) for x in raw_ins) if isinstance(raw_ins, (list, tuple)) else None
        return CrossMHA(
            heads=int(data["heads"]),
            kv_heads=int(data["kv_heads"]) if data.get("kv_heads") is not None else None,
            kv=str(data["kv"]) if data.get("kv") is not None else None,
            inputs=pair,
            dropout=float(data.get("dropout", 0.0)),
            seq_len=int(data["seq_len"]) if data.get("seq_len") is not None else None,
            src_seq_len=int(data["src_seq_len"]) if data.get("src_seq_len") is not None else None,
            name=data.get("name"),
            wire_out=w_out,
        )
    if op == "add":
        return Add(data.get("in", data.get("inputs", ())), wire_out=w_out)
    if op == "mul":
        return Mul(data.get("in", data.get("inputs", ())), wire_out=w_out)
    if op == "concat_columns":
        return ConcatColumns(data.get("in", data.get("inputs", ())), wire_out=w_out)
    if op == "conv2d":
        return Conv2d(
            out_channels=int(data["out_channels"]),
            in_channels=int(data["in_channels"]) if data.get("in_channels") is not None else None,
            height=int(data["height"]) if data.get("height") is not None else None,
            width=int(data["width"]) if data.get("width") is not None else None,
            name=data.get("name"),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "maxpool2d":
        return MaxPool2d(
            channels=int(data["channels"]) if data.get("channels") is not None else None,
            height=int(data["height"]) if data.get("height") is not None else None,
            width=int(data["width"]) if data.get("width") is not None else None,
            name=data.get("name"),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "avgpool2d":
        return AvgPool2d(
            channels=int(data["channels"]) if data.get("channels") is not None else None,
            height=int(data["height"]) if data.get("height") is not None else None,
            width=int(data["width"]) if data.get("width") is not None else None,
            name=data.get("name"),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op in _VALID_ACTIVATIONS:
        return Activation(op, wire_in=w_in, wire_out=w_out)
    if op == "dropout":
        return Dropout(
            prob=float(data.get("prob", 0.0)),
            tag=int(data["tag"]) if data.get("tag") is not None else None,
            seed=int(data.get("seed", 1)),
            wire_in=w_in,
            wire_out=w_out,
        )
    if op == "scale":
        return Scale(factor=float(data["factor"]), wire_in=w_in, wire_out=w_out)
    if op == "stage_boundary":
        return StageBoundary(name=str(data["name"]) if data.get("name") is not None else None)

    raise ValueError(f"Unsupported layer op {op!r} in declarative spec")


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


class LossSpec:
    """Base class for declarative loss specifications."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class CrossEntropy(LossSpec):
    targets: str = "targets"
    label_smoothing: float = 0.0
    ignore_index: int | None = None
    input: str | None = None
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "op": "cross_entropy",
            "targets": self.targets,
            "label_smoothing": float(self.label_smoothing),
        }
        if self.ignore_index is not None:
            d["ignore_index"] = int(self.ignore_index)
        if self.input is not None:
            d["input"] = self.input
        if self.weight != 1.0:
            d["weight"] = float(self.weight)
        return d


@dataclass(frozen=True)
class MSE(LossSpec):
    targets: str = "targets"
    input: str | None = None
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "mse", "targets": self.targets}
        if self.input is not None:
            d["input"] = self.input
        if self.weight != 1.0:
            d["weight"] = float(self.weight)
        return d


@dataclass(frozen=True)
class Sum(LossSpec):
    input: str | None = None
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "sum"}
        if self.input is not None:
            d["input"] = self.input
        if self.weight != 1.0:
            d["weight"] = float(self.weight)
        return d


def loss_from_dict(data: Mapping[str, Any]) -> LossSpec:
    op = str(data.get("op", "")).strip().lower()
    src = data.get("input", data.get("in"))
    weight = float(data.get("weight", 1.0))
    if op == "cross_entropy":
        return CrossEntropy(
            targets=str(data.get("targets", "targets")),
            label_smoothing=float(data.get("label_smoothing", 0.0)),
            ignore_index=int(data["ignore_index"]) if data.get("ignore_index") is not None else None,
            input=str(src) if src is not None else None,
            weight=weight,
        )
    if op == "mse":
        return MSE(
            targets=str(data.get("targets", "targets")),
            input=str(src) if src is not None else None,
            weight=weight,
        )
    if op == "sum":
        return Sum(input=str(src) if src is not None else None, weight=weight)
    raise ValueError(f"Unsupported loss op {op!r}; supported: cross_entropy, mse, sum")


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------


class OptimizerSpec:
    """Base class for declarative optimizer specifications."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class AdamW(OptimizerSpec):
    lr: float = 1e-3
    weight_decay: float = 0.0
    clip_norm: float = 0.0
    warmup_steps: int = 0
    lr_schedule: str | None = None
    total_steps: int | None = None
    min_lr_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": "adam",
            "lr": float(self.lr),
            "weight_decay": float(self.weight_decay),
            "clip_norm": float(self.clip_norm),
        }
        if self.warmup_steps:
            d["warmup_steps"] = int(self.warmup_steps)
        if self.lr_schedule is not None:
            d["lr_schedule"] = self.lr_schedule
        if self.total_steps is not None:
            d["total_steps"] = int(self.total_steps)
        if self.min_lr_ratio is not None:
            d["min_lr_ratio"] = float(self.min_lr_ratio)
        return d


@dataclass(frozen=True)
class Muon(OptimizerSpec):
    lr: float = 1e-3
    muon_lr_mult: float | None = None
    muon_learning_rate: float | None = None
    muon_momentum: float = 0.95
    muon_ns_steps: int | None = None
    muon_steps: int | None = None
    weight_decay: float = 0.0
    clip_norm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "kind": "muon",
            "lr": float(self.lr),
            "muon_momentum": float(self.muon_momentum),
        }
        if self.muon_lr_mult is not None:
            d["muon_lr_mult"] = float(self.muon_lr_mult)
        if self.muon_learning_rate is not None:
            d["muon_learning_rate"] = float(self.muon_learning_rate)
        if self.muon_ns_steps is not None:
            d["muon_ns_steps"] = int(self.muon_ns_steps)
        if self.muon_steps is not None:
            d["muon_steps"] = int(self.muon_steps)
        if self.weight_decay:
            d["weight_decay"] = float(self.weight_decay)
        if self.clip_norm:
            d["clip_norm"] = float(self.clip_norm)
        return d


@dataclass(frozen=True)
class SGD(OptimizerSpec):
    lr: float = 1e-2
    clip_norm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": "sgd", "lr": float(self.lr)}
        if self.clip_norm:
            d["clip_norm"] = float(self.clip_norm)
        return d


def optimizer_from_dict(data: Mapping[str, Any]) -> OptimizerSpec:
    kind = str(data.get("kind", data.get("optimizer", "adam"))).strip().lower()
    lr = float(data.get("lr", data.get("learning_rate", 1e-3)))
    if kind in ("adam", "adamw"):
        return AdamW(
            lr=lr,
            weight_decay=float(data.get("weight_decay", 0.0)),
            clip_norm=float(data.get("clip_norm", 0.0)),
            warmup_steps=int(data.get("warmup_steps", 0)),
            lr_schedule=data.get("lr_schedule"),
            total_steps=int(data["total_steps"]) if data.get("total_steps") is not None else None,
            min_lr_ratio=float(data["min_lr_ratio"]) if data.get("min_lr_ratio") is not None else None,
        )
    if kind == "muon":
        return Muon(
            lr=lr,
            muon_lr_mult=float(data["muon_lr_mult"]) if data.get("muon_lr_mult") is not None else None,
            muon_learning_rate=float(data["muon_learning_rate"]) if data.get("muon_learning_rate") is not None else None,
            muon_momentum=float(data.get("muon_momentum", 0.95)),
            muon_ns_steps=int(data["muon_ns_steps"]) if data.get("muon_ns_steps") is not None else None,
            muon_steps=int(data["muon_steps"]) if data.get("muon_steps") is not None else None,
            weight_decay=float(data.get("weight_decay", 0.0)),
            clip_norm=float(data.get("clip_norm", 0.0)),
        )
    if kind == "sgd":
        return SGD(lr=lr, clip_norm=float(data.get("clip_norm", 0.0)))
    raise ValueError(f"Unsupported optimizer kind {kind!r}; supported: adam, adamw, muon, sgd")


# ---------------------------------------------------------------------------
# Top-Level ModelSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Declarative model specification that compiles directly onto ``ShapeTape``."""

    name: str
    inputs: dict[str, Input]
    layers: tuple[LayerSpec, ...]
    loss: LossSpec | tuple[LossSpec, ...] | None = None
    optimizer: OptimizerSpec | None = None
    dataset: str | None = None
    num_microbatches: int | None = None

    def __init__(
        self,
        name: str,
        inputs: Mapping[str, Input],
        layers: Sequence[LayerSpec],
        *,
        loss: LossSpec | Sequence[LossSpec] | None = None,
        optimizer: OptimizerSpec | None = None,
        dataset: str | None = None,
        num_microbatches: int | None = None,
    ) -> None:
        if not name or not str(name).strip():
            raise ValueError("ModelSpec name must be a non-empty string")
        if not inputs:
            raise ValueError("ModelSpec requires at least one input")
        layer_tuple = tuple(layers)
        if not layer_tuple:
            raise ValueError("ModelSpec requires at least one layer")
        norm_loss: LossSpec | tuple[LossSpec, ...] | None
        if isinstance(loss, (list, tuple)):
            norm_loss = tuple(loss)
        else:
            norm_loss = loss
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "inputs", dict(inputs))
        object.__setattr__(self, "layers", layer_tuple)
        object.__setattr__(self, "loss", norm_loss)
        object.__setattr__(self, "optimizer", optimizer)
        object.__setattr__(self, "dataset", dataset)
        object.__setattr__(
            self,
            "num_microbatches",
            int(num_microbatches) if num_microbatches is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.dataset is not None:
            d["dataset"] = self.dataset
        if self.num_microbatches is not None:
            d["num_microbatches"] = self.num_microbatches
        d["inputs"] = {k: v.to_dict() for k, v in self.inputs.items()}
        d["layers"] = [layer.to_dict() for layer in self.layers]
        if self.loss is not None:
            if isinstance(self.loss, tuple):
                d["loss"] = [ls.to_dict() for ls in self.loss]
            else:
                d["loss"] = self.loss.to_dict()
        if self.optimizer is not None:
            d["optimizer"] = self.optimizer.to_dict()
        return d

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        if out.suffix.lower() != ".json":
            raise ValueError(f"ModelSpec.save currently supports .json files, got {out.suffix!r}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelSpec:
        raw_inputs = data.get("inputs") or {}
        inputs = {k: Input.from_dict(v) for k, v in raw_inputs.items()}
        layers = [layer_from_dict(item) for item in (data.get("layers") or [])]
        raw_loss = data.get("loss")
        if isinstance(raw_loss, list):
            loss: LossSpec | tuple[LossSpec, ...] | None = tuple(
                loss_from_dict(item) for item in raw_loss
            )
        elif raw_loss is not None:
            loss = loss_from_dict(raw_loss)
        else:
            loss = None
        optimizer = (
            optimizer_from_dict(data["optimizer"])
            if data.get("optimizer") is not None
            else None
        )
        return cls(
            name=str(data.get("name", "declarative-model")),
            inputs=inputs,
            layers=layers,
            loss=loss,
            optimizer=optimizer,
            dataset=str(data["dataset"]) if data.get("dataset") is not None else None,
            num_microbatches=data.get("num_microbatches"),
        )

    @classmethod
    def load(cls, path: str | Path) -> ModelSpec:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"ModelSpec file not found: {p}")
        suffix = p.suffix.lower()
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        elif suffix == ".toml":
            data = tomllib.loads(p.read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Unsupported ModelSpec file extension {suffix!r} (expected .json or .toml)")
        return cls.from_dict(data)

    def compile(
        self,
        *,
        backward: bool = False,
        ids_override: Mapping[str, Any] | None = None,
        targets_override: Any = None,
    ) -> CompiledDeclarativeTape:
        """Compile this specification directly onto a ``ShapeTape``."""
        return build_shape_tape_from_spec(
            self.to_dict(),
            backward=backward,
            ids_override=ids_override,
            targets_override=targets_override,
        )

    def init_weights(
        self, *, seed: int = 2026, dtype: Any = np.float32
    ) -> dict[str, np.ndarray]:
        """Compile and deterministically initialize all parameters."""
        return init_weights_from_tape(self.compile(backward=False), seed=seed, dtype=dtype)

    def to_step_plan(self, *, seed: int = 2026, dtype: Any = np.float32):
        """Compile and lower directly to a native ``(StepPlan, weights, moments)``."""
        return lower_shape_tape_to_step_plan(
            self.compile(backward=True), seed=seed, dtype=dtype
        )


__all__ = [
    "Activation",
    "AdamW",
    "Add",
    "AvgPool2d",
    "CausalMHA",
    "ConcatColumns",
    "Conv2d",
    "CrossEntropy",
    "CrossMHA",
    "Dropout",
    "Embedding",
    "Input",
    "LayerNorm",
    "LayerSpec",
    "Linear",
    "LossSpec",
    "MSE",
    "MaxPool2d",
    "ModelSpec",
    "Mul",
    "Muon",
    "OptimizerSpec",
    "Parallel",
    "RMSNorm",
    "Repeat",
    "Residual",
    "RoPE",
    "SGD",
    "Scale",
    "StageBoundary",
    "Sum",
    "layer_from_dict",
    "loss_from_dict",
    "optimizer_from_dict",
]
