"""Typed Python DSL for declarative Ygaraty models (1-to-1 with JSON/TOML recipes).

Every object in this module is a lightweight, immutable specification dataclass
that serializes cleanly to the declarative JSON/TOML schema and compiles directly
onto a ``ShapeTape`` via ``ygaraty.compiler.graph.declarative``.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ygaraty.compiler.graph.declarative import (
    CompiledDeclarativeTape,
    build_shape_tape_from_spec,
    init_weights_from_tape,
    lower_shape_tape_to_step_plan,
)

_VALID_ACTIVATIONS = frozenset({"relu", "sigmoid", "tanh", "softmax"})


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


@dataclass(frozen=True)
class Embedding(LayerSpec):
    vocab: int
    dim: int
    input: str = "tokens"
    name: str | None = None
    padding_idx: int | None = None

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
        return d


@dataclass(frozen=True)
class Linear(LayerSpec):
    out: int
    bias: bool = True
    name: str | None = None

    def __post_init__(self) -> None:
        if int(self.out) < 1:
            raise ValueError("Linear out dimension must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "linear", "out": int(self.out), "bias": bool(self.bias)}
        if self.name is not None:
            d["name"] = self.name
        return d


@dataclass(frozen=True)
class LayerNorm(LayerSpec):
    eps: float = 1e-5
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "layer_norm", "eps": float(self.eps)}
        if self.name is not None:
            d["name"] = self.name
        return d


@dataclass(frozen=True)
class CausalMHA(LayerSpec):
    heads: int
    dropout: float = 0.0
    seq_len: int | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if int(self.heads) < 1:
            raise ValueError("CausalMHA heads must be a positive integer")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"CausalMHA dropout must be in [0, 1), got {self.dropout}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "mha_causal", "heads": int(self.heads)}
        if self.dropout:
            d["dropout"] = float(self.dropout)
        if self.seq_len is not None:
            d["seq_len"] = int(self.seq_len)
        if self.name is not None:
            d["name"] = self.name
        return d


@dataclass(frozen=True)
class Conv2d(LayerSpec):
    out_channels: int
    in_channels: int | None = None
    height: int | None = None
    width: int | None = None
    name: str | None = None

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
        return d


@dataclass(frozen=True)
class MaxPool2d(LayerSpec):
    channels: int | None = None
    height: int | None = None
    width: int | None = None
    name: str | None = None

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
        return d


@dataclass(frozen=True)
class AvgPool2d(LayerSpec):
    channels: int | None = None
    height: int | None = None
    width: int | None = None
    name: str | None = None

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
        return d


@dataclass(frozen=True)
class Activation(LayerSpec):
    kind: str

    def __post_init__(self) -> None:
        k = str(self.kind).strip().lower()
        if k not in _VALID_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {self.kind!r}; supported: {sorted(_VALID_ACTIVATIONS)}"
            )
        object.__setattr__(self, "kind", k)

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.kind}


@dataclass(frozen=True)
class Dropout(LayerSpec):
    prob: float
    tag: int | None = None
    seed: int = 1

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.prob) < 1.0:
            raise ValueError(f"Dropout prob must be in [0, 1), got {self.prob}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"op": "dropout", "prob": float(self.prob)}
        if self.tag is not None:
            d["tag"] = int(self.tag)
        if self.seed != 1:
            d["seed"] = int(self.seed)
        return d


@dataclass(frozen=True)
class Scale(LayerSpec):
    factor: float

    def to_dict(self) -> dict[str, Any]:
        return {"op": "scale", "factor": float(self.factor)}


@dataclass(frozen=True)
class Residual(LayerSpec):
    layers: tuple[LayerSpec, ...]

    def __init__(self, layers: Sequence[LayerSpec]) -> None:
        items = tuple(layers)
        if not items:
            raise ValueError("Residual block requires at least one layer")
        object.__setattr__(self, "layers", items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": "residual",
            "layers": [layer.to_dict() for layer in self.layers],
        }


@dataclass(frozen=True)
class Repeat(LayerSpec):
    count: int
    layers: tuple[LayerSpec, ...]
    prefix: str = "l"

    def __init__(
        self, count: int, layers: Sequence[LayerSpec], *, prefix: str = "l"
    ) -> None:
        if int(count) < 1:
            raise ValueError(f"Repeat count must be >= 1, got {count}")
        items = tuple(layers)
        if not items:
            raise ValueError("Repeat block requires at least one layer")
        object.__setattr__(self, "count", int(count))
        object.__setattr__(self, "layers", items)
        object.__setattr__(self, "prefix", str(prefix))

    def to_dict(self) -> dict[str, Any]:
        return {
            "repeat": self.count,
            "prefix": self.prefix,
            "layers": [layer.to_dict() for layer in self.layers],
        }


def layer_from_dict(data: Mapping[str, Any]) -> LayerSpec:
    """Deserialize a single declarative layer or block dict into a typed ``LayerSpec``."""
    if "repeat" in data:
        return Repeat(
            count=int(data["repeat"]),
            layers=[layer_from_dict(sub) for sub in data["layers"]],
            prefix=str(data.get("prefix", "l")),
        )

    op = str(data.get("op", "")).strip().lower()
    if op == "residual":
        return Residual([layer_from_dict(sub) for sub in data["layers"]])
    if op == "embedding":
        return Embedding(
            vocab=int(data["vocab"]),
            dim=int(data["dim"]),
            input=str(data.get("input", "tokens")),
            name=data.get("name"),
            padding_idx=data.get("padding_idx"),
        )
    if op == "linear":
        return Linear(
            out=int(data["out"]),
            bias=bool(data.get("bias", True)),
            name=data.get("name"),
        )
    if op == "layer_norm":
        return LayerNorm(
            eps=float(data.get("eps", data.get("epsilon", 1e-5))),
            name=data.get("name"),
        )
    if op == "mha_causal":
        return CausalMHA(
            heads=int(data["heads"]),
            dropout=float(data.get("dropout", 0.0)),
            seq_len=int(data["seq_len"]) if data.get("seq_len") is not None else None,
            name=data.get("name"),
        )
    if op == "conv2d":
        return Conv2d(
            out_channels=int(data["out_channels"]),
            in_channels=int(data["in_channels"]) if data.get("in_channels") is not None else None,
            height=int(data["height"]) if data.get("height") is not None else None,
            width=int(data["width"]) if data.get("width") is not None else None,
            name=data.get("name"),
        )
    if op == "maxpool2d":
        return MaxPool2d(
            channels=int(data["channels"]) if data.get("channels") is not None else None,
            height=int(data["height"]) if data.get("height") is not None else None,
            width=int(data["width"]) if data.get("width") is not None else None,
            name=data.get("name"),
        )
    if op == "avgpool2d":
        return AvgPool2d(
            channels=int(data["channels"]) if data.get("channels") is not None else None,
            height=int(data["height"]) if data.get("height") is not None else None,
            width=int(data["width"]) if data.get("width") is not None else None,
            name=data.get("name"),
        )
    if op in _VALID_ACTIVATIONS:
        return Activation(op)
    if op == "dropout":
        return Dropout(
            prob=float(data.get("prob", 0.0)),
            tag=int(data["tag"]) if data.get("tag") is not None else None,
            seed=int(data.get("seed", 1)),
        )
    if op == "scale":
        return Scale(factor=float(data["factor"]))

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

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "op": "cross_entropy",
            "targets": self.targets,
            "label_smoothing": float(self.label_smoothing),
        }
        if self.ignore_index is not None:
            d["ignore_index"] = int(self.ignore_index)
        return d


@dataclass(frozen=True)
class MSE(LossSpec):
    targets: str = "targets"

    def to_dict(self) -> dict[str, Any]:
        return {"op": "mse", "targets": self.targets}


@dataclass(frozen=True)
class Sum(LossSpec):
    def to_dict(self) -> dict[str, Any]:
        return {"op": "sum"}


def loss_from_dict(data: Mapping[str, Any]) -> LossSpec:
    op = str(data.get("op", "")).strip().lower()
    if op == "cross_entropy":
        return CrossEntropy(
            targets=str(data.get("targets", "targets")),
            label_smoothing=float(data.get("label_smoothing", 0.0)),
            ignore_index=int(data["ignore_index"]) if data.get("ignore_index") is not None else None,
        )
    if op == "mse":
        return MSE(targets=str(data.get("targets", "targets")))
    if op == "sum":
        return Sum()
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
    loss: LossSpec | None = None
    optimizer: OptimizerSpec | None = None
    dataset: str | None = None
    num_microbatches: int | None = None

    def __init__(
        self,
        name: str,
        inputs: Mapping[str, Input],
        layers: Sequence[LayerSpec],
        *,
        loss: LossSpec | None = None,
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
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "inputs", dict(inputs))
        object.__setattr__(self, "layers", layer_tuple)
        object.__setattr__(self, "loss", loss)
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
        loss = loss_from_dict(data["loss"]) if data.get("loss") is not None else None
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
    "AvgPool2d",
    "CausalMHA",
    "Conv2d",
    "CrossEntropy",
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
    "Muon",
    "OptimizerSpec",
    "Repeat",
    "Residual",
    "SGD",
    "Scale",
    "Sum",
    "layer_from_dict",
    "loss_from_dict",
    "optimizer_from_dict",
]
