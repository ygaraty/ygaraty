"""Ygaraty's public model registry, read from the committed models.toml.

This is the open-source project's own list. Hosts such as Kaa keep separate
registries and never import it.
"""

import tomllib
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

SCHEMA = 1
_MODEL_KEYS = {"family", "layers", "splits", "memory_gb", "evidence", "validation", "hf"}
_HF_KEYS = {"repo", "quant", "revision", "drafter", "download_bytes", "state_16k_kib", "metadata_repo"}


@dataclass(frozen=True, slots=True)
class HfSource:
    repo: str
    quant: str | None = None
    revision: str = "main"
    drafter: str | None = None
    download_bytes: int | None = None
    state_16k_kib: int | None = None
    metadata_repo: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRecord:
    model_id: str
    family: str
    layers: int
    splits: tuple[int, ...]
    memory_gb: int
    evidence: str
    validation: str
    hf: HfSource | None = None


@dataclass(frozen=True, slots=True)
class Registry:
    models: dict[str, ModelRecord]


def _int(value, name, low=1):
    if type(value) is not int or value < low:
        raise ValueError(f"models.toml: {name} must be an integer >= {low}")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"models.toml: {name} must be a non-empty string")
    return value


def _hf(name, raw):
    if not isinstance(raw, dict) or not set(raw) <= _HF_KEYS or "repo" not in raw:
        raise ValueError(f"models.toml: {name}.hf needs repo and only supported HF fields")
    return HfSource(
        _text(raw["repo"], f"{name}.hf.repo"),
        _text(raw["quant"], f"{name}.hf.quant") if "quant" in raw else None,
        _text(raw["revision"], f"{name}.hf.revision") if "revision" in raw else "main",
        _text(raw["drafter"], f"{name}.hf.drafter") if "drafter" in raw else None,
        _int(raw["download_bytes"], name) if "download_bytes" in raw else None,
        _int(raw["state_16k_kib"], name) if "state_16k_kib" in raw else None,
        _text(raw["metadata_repo"], name) if "metadata_repo" in raw else None,
    )


def parse(data):
    """Validate a parsed models.toml; unknown or missing keys are errors."""
    if data.get("schema") != SCHEMA or set(data) != {"schema", "models"}:
        raise ValueError(f"models.toml: expected schema = {SCHEMA} and models")
    models = {}
    required = _MODEL_KEYS - {"hf"}
    for name, raw in data["models"].items():
        if not isinstance(raw, dict) or not set(raw) <= _MODEL_KEYS or not required <= set(raw):
            raise ValueError(f"models.toml: {name} needs exactly {sorted(required)} (+ optional hf)")
        layers = _int(raw["layers"], f"{name}.layers")
        splits = raw["splits"]
        if (
            not isinstance(splits, list)
            or len(splits) < 2
            or splits[0] != 0
            or splits[-1] != layers
            or splits != sorted(set(splits))
        ):
            raise ValueError(f"models.toml: {name}.splits must rise from 0 to layers")
        models[name] = ModelRecord(
            name,
            _text(raw["family"], f"{name}.family"),
            layers,
            tuple(_int(s, f"{name}.splits", 0) for s in splits),
            _int(raw["memory_gb"], f"{name}.memory_gb"),
            _text(raw["evidence"], f"{name}.evidence"),
            _text(raw["validation"], f"{name}.validation"),
            _hf(name, raw["hf"]) if "hf" in raw else None,
        )
    return Registry(models)


@cache
def load():
    text = files(__package__).joinpath("models.toml").read_text(encoding="utf-8")
    return parse(tomllib.loads(text))


def worker_runtime(model, family=None):
    """Choose the same contributor runtime for local and managed SSH workers."""
    if family is None and model:
        from .checkpoints.source import parse_model_ref

        ref = parse_model_ref(model)
        records = load().models
        record = records.get(ref.target.lower())
        if ref.kind == "hf_repo":
            record = next(
                (r for r in records.values() if r.hf and r.hf.repo == ref.target), None
            )
        family = record.family if record else None
    return "deno" if family == "inkling2" else "native"
