"""Load declarative (.json/.toml) or Python (.py) training recipe files from disk.

Allows every ``ygaraty train`` subcommand to take ``--recipe path/to/recipe.{json,toml,py}``
(or ``path/to/recipe.py:callable``) so model definitions live in user-owned files
rather than hardcoded CLI presets.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DiLoCoRecipeBundle:
    """Model-agnostic training bundle consumed by synchronous DiLoCo."""

    name: str
    input_schema: dict[str, dict[str, Any]]
    input_vocabs: dict[str, int]
    target_classes: dict[str, int]
    optimizer_spec: dict[str, Any]
    batch_size: int
    tokens_per_step: int
    step_plan_builder: Any
    eval_step_plan_builder: Any | None = None
    dataset: str | None = None
    summary: dict[str, Any] | None = None


@dataclass(frozen=True)
class LoadedRecipe:
    """Normalized handle for a recipe loaded from a JSON, TOML, or Python file."""

    source: Path
    kind: str
    name: str
    config: dict[str, Any]
    python_obj: Any = None

    def _resolved_declarative_obj(self) -> Any:
        from ygaraty.compiler.graph.declarative import (
            CompiledDeclarativeTape,
            is_declarative_graph_spec,
        )
        from ygaraty.spec import ModelSpec

        if isinstance(self.python_obj, (CompiledDeclarativeTape, ModelSpec)):
            return self.python_obj
        if callable(self.python_obj):
            try:
                built = self.python_obj()
            except TypeError:
                built = None
            if isinstance(built, (CompiledDeclarativeTape, ModelSpec)):
                return built
            if isinstance(built, dict) and is_declarative_graph_spec(built):
                return built
        if is_declarative_graph_spec(self.config):
            return self.config
        return None

    def is_declarative(self) -> bool:
        return self._resolved_declarative_obj() is not None

    def to_shape_tape(
        self,
        *,
        backward: bool = False,
        ids_override: dict[str, Any] | None = None,
        targets_override: Any = None,
    ):
        """Compile a declarative JSON/TOML or Python ``ModelSpec`` recipe onto a ``ShapeTape``."""
        from ygaraty.compiler.graph.declarative import (
            CompiledDeclarativeTape,
            build_shape_tape_from_spec,
        )
        from ygaraty.spec import ModelSpec

        if isinstance(self.python_obj, CompiledDeclarativeTape):
            return self.python_obj
        if isinstance(self.python_obj, ModelSpec):
            return self.python_obj.compile(
                backward=backward,
                ids_override=ids_override,
                targets_override=targets_override,
            )
        if callable(self.python_obj):
            built = self.python_obj()
            if isinstance(built, CompiledDeclarativeTape):
                return built
            if isinstance(built, ModelSpec):
                return built.compile(
                    backward=backward,
                    ids_override=ids_override,
                    targets_override=targets_override,
                )
            if isinstance(built, dict):
                return build_shape_tape_from_spec(
                    built,
                    backward=backward,
                    ids_override=ids_override,
                    targets_override=targets_override,
                )
        return build_shape_tape_from_spec(
            self.config,
            backward=backward,
            ids_override=ids_override,
            targets_override=targets_override,
        )

    def to_step_plan(self, *, seed: int = 2026, dtype: Any = None):
        """Lower a declarative recipe directly to a native ``(StepPlan, weights, moments)``."""
        import numpy as np

        from ygaraty.compiler.graph.declarative import lower_shape_tape_to_step_plan

        compiled = self.to_shape_tape(backward=True)
        return lower_shape_tape_to_step_plan(
            compiled, seed=seed, dtype=np.float32 if dtype is None else dtype
        )

    def to_diloco_bundle(
        self,
        *,
        batch_size_override: int | None = None,
        learning_rate_override: float | None = None,
    ) -> DiLoCoRecipeBundle:
        """Build a model-agnostic ``DiLoCoRecipeBundle`` for any recipe type."""
        import numpy as np

        if self.is_declarative():
            compiled = self.to_shape_tape(backward=False)
            summary = dict(compiled.summary)
            input_schema = {
                k: {
                    "dtype": str(v.get("dtype", "float32")).lower(),
                    "shape": [int(d) for d in v["shape"]],
                }
                for k, v in compiled.inputs.items()
            }
            batch_size = int(summary.get("batch") or 1)
            seq_len = int(summary.get("seq_len") or 0)
            tokens_per_step = batch_size * seq_len if seq_len > 0 else 0
            opt_spec = dict(compiled.optimizer_spec or {})
            if learning_rate_override is not None:
                opt_spec["lr"] = float(learning_rate_override)

            def _build_decl(seed: int):
                return self.to_step_plan(seed=seed)

            return DiLoCoRecipeBundle(
                name=compiled.name,
                input_schema=input_schema,
                input_vocabs=dict(summary.get("input_vocabs") or {}),
                target_classes=dict(summary.get("target_classes") or {}),
                optimizer_spec=opt_spec,
                batch_size=batch_size,
                tokens_per_step=tokens_per_step,
                step_plan_builder=_build_decl,
                eval_step_plan_builder=_build_decl,
                dataset=summary.get("dataset"),
                summary=summary,
            )

        # Legacy Python Recipe object (e.g. MLPRecipe, ConvNetRecipe, TransformerRecipe)
        if self.python_obj is not None:
            built_obj = (
                self.python_obj(learning_rate=learning_rate_override)
                if callable(self.python_obj)
                else self.python_obj
            )
            if hasattr(built_obj, "compile") and hasattr(built_obj, "initial_weights"):
                from ygaraty.training.mlp import ImageBatch, MLPRecipe

                if isinstance(built_obj, MLPRecipe):
                    bs = int(batch_size_override or 8)
                    in_dim = int(built_obj.config["inputs"])
                    n_classes = int(built_obj.config["classes"])
                    input_schema = {
                        "x": {"dtype": "float32", "shape": [bs, in_dim]},
                        "targets": {"dtype": "int32", "shape": [bs]},
                    }

                    def _build_mlp(seed: int):
                        dummy = ImageBatch(
                            np.zeros((bs, in_dim), dtype=np.float64),
                            np.zeros((bs,), dtype=np.int64),
                        )
                        plan = built_obj.compile(dummy, step=1)
                        # Tag cross_entropy/ce_backward tasks with target_name="targets"
                        for t in plan.tasks:
                            if t.op in ("cross_entropy", "ce_backward"):
                                t.attrs["target_name"] = "targets"
                        w = {
                            k: v.astype(np.float32)
                            for k, v in built_obj.initial_weights(seed=seed).items()
                        }
                        m = {
                            kind: {k: np.zeros_like(v) for k, v in w.items()}
                            for kind in ("m", "v")
                        }
                        return plan, w, m

                    return DiLoCoRecipeBundle(
                        name=self.name,
                        input_schema=input_schema,
                        input_vocabs={},
                        target_classes={"targets": n_classes},
                        optimizer_spec={
                            "kind": "adam",
                            "lr": float(built_obj.learning_rate),
                        },
                        batch_size=bs,
                        tokens_per_step=0,
                        step_plan_builder=_build_mlp,
                        eval_step_plan_builder=_build_mlp,
                        summary={"kind": "mlp", "inputs": in_dim, "classes": n_classes},
                    )

        # Fallback: flat causal_lm / TransformerTierSpec JSON/TOML/Python spec
        from ygaraty.training.lan_diloco_transformer import (
            TransformerTierSpec,
            build_transformer_step_plan,
        )

        spec = self.to_transformer_tier_spec()
        if learning_rate_override is not None:
            from dataclasses import replace

            spec = replace(spec, lr=float(learning_rate_override))
        if spec.enc_layers > 0:
            src_t = spec.src_seq_len or spec.seq_len
            input_schema = {
                "src_tokens": {"dtype": "int32", "shape": [spec.batch, src_t]},
                "tgt_tokens": {"dtype": "int32", "shape": [spec.batch, spec.seq_len]},
                "targets": {"dtype": "int32", "shape": [spec.batch, spec.seq_len]},
            }
            input_vocabs = {"src_tokens": spec.vocab, "tgt_tokens": spec.vocab}
        else:
            input_schema = {
                "tokens": {"dtype": "int32", "shape": [spec.batch, spec.seq_len]},
                "targets": {"dtype": "int32", "shape": [spec.batch, spec.seq_len]},
            }
            input_vocabs = {"tokens": spec.vocab}

        eval_spec = TransformerTierSpec(
            name=spec.name,
            layers=spec.layers,
            hidden=spec.hidden,
            ffn=spec.ffn,
            heads=spec.heads,
            vocab=spec.vocab,
            batch=spec.batch,
            seq_len=spec.seq_len,
            lr=spec.lr,
            label_smoothing=0.0,
            weight_decay=0.0,
            dropout=0.0,
            warmup_steps=0,
            ignore_index=spec.ignore_index,
            clip_norm=0.0,
            enc_layers=spec.enc_layers,
            src_seq_len=spec.src_seq_len,
        )
        return DiLoCoRecipeBundle(
            name=spec.name,
            input_schema=input_schema,
            input_vocabs=input_vocabs,
            target_classes={"targets": spec.vocab},
            optimizer_spec={
                "kind": spec.optimizer,
                "lr": spec.lr,
                "warmup_steps": spec.warmup_steps,
                "lr_schedule": spec.lr_schedule,
                "total_steps": spec.total_steps,
                "min_lr_ratio": spec.min_lr_ratio,
                "dropout": spec.dropout,
            },
            batch_size=spec.batch,
            tokens_per_step=spec.batch * spec.seq_len,
            step_plan_builder=lambda seed: build_transformer_step_plan(spec, seed=seed),
            eval_step_plan_builder=lambda seed: build_transformer_step_plan(eval_spec, seed=seed),
            summary={"vocab": spec.vocab, "layers": spec.layers, "hidden": spec.hidden},
        )

    def _normalized_spec_dict(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """If ``cfg`` is a declarative layer-by-layer graph, compile & validate it on ShapeTape."""
        from ygaraty.compiler.graph.declarative import (
            build_shape_tape_from_spec,
            is_declarative_graph_spec,
        )

        if not is_declarative_graph_spec(cfg):
            return cfg
        compiled = build_shape_tape_from_spec(cfg, backward=False)
        flat = dict(compiled.summary)
        opt = compiled.optimizer_spec
        flat["optimizer"] = str(opt.get("kind", opt.get("optimizer", "adam")))
        if "lr" in opt or "learning_rate" in opt:
            flat["lr"] = float(opt.get("lr", opt.get("learning_rate")))
        for opt_key in (
            "weight_decay",
            "clip_norm",
            "warmup_steps",
            "lr_schedule",
            "total_steps",
            "min_lr_ratio",
            "muon_lr_mult",
            "muon_learning_rate",
            "muon_momentum",
            "muon_ns_steps",
            "muon_steps",
        ):
            if opt_key in opt:
                flat[opt_key] = opt[opt_key]
        return flat

    def to_transformer_tier_spec(self):
        from ygaraty.spec import ModelSpec
        from ygaraty.training.lan_diloco_transformer import TransformerTierSpec

        if isinstance(self.python_obj, TransformerTierSpec):
            return self.python_obj
        if isinstance(self.python_obj, ModelSpec):
            return _dict_to_transformer_tier_spec(
                self._normalized_spec_dict(self.python_obj.to_dict()),
                fallback_name=self.name,
            )
        if callable(self.python_obj):
            built = self.python_obj()
            if isinstance(built, TransformerTierSpec):
                return built
            if isinstance(built, ModelSpec):
                return _dict_to_transformer_tier_spec(
                    self._normalized_spec_dict(built.to_dict()),
                    fallback_name=self.name,
                )
            if isinstance(built, dict):
                return _dict_to_transformer_tier_spec(
                    self._normalized_spec_dict(built), fallback_name=self.name
                )
        return _dict_to_transformer_tier_spec(
            self._normalized_spec_dict(self.config), fallback_name=self.name
        )

    def to_pipeline_spec(self):
        from ygaraty.spec import ModelSpec
        from ygaraty.training.lan_1f1b_transformer import PipelineModelSpec

        if isinstance(self.python_obj, PipelineModelSpec):
            return self.python_obj
        if isinstance(self.python_obj, ModelSpec):
            return _dict_to_pipeline_spec(
                self._normalized_spec_dict(self.python_obj.to_dict()),
                fallback_name=self.name,
            )
        if callable(self.python_obj):
            built = self.python_obj()
            if isinstance(built, PipelineModelSpec):
                return built
            if isinstance(built, ModelSpec):
                return _dict_to_pipeline_spec(
                    self._normalized_spec_dict(built.to_dict()),
                    fallback_name=self.name,
                )
            if isinstance(built, dict):
                return _dict_to_pipeline_spec(
                    self._normalized_spec_dict(built), fallback_name=self.name
                )
        return _dict_to_pipeline_spec(
            self._normalized_spec_dict(self.config), fallback_name=self.name
        )

    def to_local_recipe(
        self,
        *,
        learning_rate: float | None = None,
        tile_size: int = 512,
        portable: bool = False,
    ):
        """Instantiate a local DiLoCo Recipe object (for `ygaraty train`)."""
        if self.python_obj is not None:
            if callable(self.python_obj):
                return self.python_obj(learning_rate=learning_rate)
            return self.python_obj

        from ygaraty.training.recipe_registry import get_recipe

        cfg = self._normalized_spec_dict(dict(self.config))
        lr = float(
            learning_rate
            if learning_rate is not None
            else cfg.get("learning_rate", cfg.get("lr", 0.0005))
        )
        kind = self.kind.lower()
        if kind == "declarative":
            if cfg.get("channels"):
                return get_recipe("convnet")(
                    channels=tuple(cfg["channels"]),
                    learning_rate=lr,
                    optimizer=str(cfg.get("optimizer", "adam")),
                )
            if cfg.get("vocab"):
                model_cfg = {
                    "vocab": int(cfg["vocab"]),
                    "embedding": int(cfg.get("hidden") or 8),
                    "hidden": int(cfg.get("ffn") or (cfg.get("hidden") or 8) * 2),
                    "layers": int(cfg.get("layers") or 1),
                    "heads": int(cfg.get("heads") or 2),
                    "max_length": int(cfg.get("seq_len") or 8),
                    "dropout": float(cfg.get("dropout") or 0.0),
                }
                return get_recipe("transformer")(
                    config=model_cfg,
                    learning_rate=lr,
                    tile_size=tile_size,
                    portable=portable,
                )
        if kind in ("transformer", "translation", "seq2seq"):
            model_cfg = dict(cfg.get("model", cfg))
            for meta_key in ("kind", "name", "learning_rate", "lr", "optimizer"):
                model_cfg.pop(meta_key, None)
            return get_recipe("transformer")(
                config=model_cfg,
                learning_rate=lr,
                tile_size=tile_size,
                portable=portable,
            )
        if kind == "mlp":
            model_cfg = dict(cfg.get("model", cfg))
            for meta_key in ("kind", "name", "learning_rate", "lr", "optimizer"):
                model_cfg.pop(meta_key, None)
            return get_recipe("mlp")(config=model_cfg, learning_rate=lr)
        if kind == "convnet":
            channels = tuple(cfg.get("channels", (8, 16, 16)))
            return get_recipe("convnet")(
                channels=channels,
                learning_rate=lr,
                optimizer=str(cfg.get("optimizer", "adam")),
            )
        raise ValueError(
            f"Unsupported recipe kind {self.kind!r} in {self.source} for `ygaraty train`"
        )

    def serve_overrides(self) -> dict[str, Any]:
        """Extract `ygaraty train serve` hyperparameters from a recipe file."""
        from ygaraty.spec import ModelSpec

        cfg = self.config
        if isinstance(self.python_obj, ModelSpec):
            cfg = self.python_obj.to_dict()
        elif callable(self.python_obj):
            built = self.python_obj()
            if isinstance(built, ModelSpec):
                cfg = built.to_dict()
            elif isinstance(built, dict):
                cfg = built
        cfg = self._normalized_spec_dict(cfg)
        out: dict[str, Any] = {}
        if "dataset" in cfg and cfg["dataset"]:
            out["dataset"] = str(cfg["dataset"])
        if "channels" in cfg and cfg["channels"]:
            out["channels"] = [int(c) for c in cfg["channels"]]
        if "learning_rate" in cfg or "lr" in cfg:
            out["learning_rate"] = float(cfg.get("learning_rate", cfg.get("lr")))
        if "optimizer" in cfg:
            out["optimizer"] = str(cfg["optimizer"])
        if "batch_size" in cfg or "batch" in cfg:
            out["batch_size"] = int(cfg.get("batch_size", cfg.get("batch")))
        if "muon_learning_rate" in cfg:
            out["muon_learning_rate"] = float(cfg["muon_learning_rate"])
        if "muon_momentum" in cfg:
            out["muon_momentum"] = float(cfg["muon_momentum"])
        if "muon_steps" in cfg:
            out["muon_steps"] = int(cfg["muon_steps"])
        return out


def _pick(cfg: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in cfg and cfg[key] is not None:
            return cfg[key]
    return default


def _dict_to_transformer_tier_spec(cfg: dict[str, Any], *, fallback_name: str):
    from ygaraty.training.lan_diloco_transformer import TransformerTierSpec

    hidden = int(_pick(cfg, "hidden", "d_model", default=128))
    return TransformerTierSpec(
        name=str(_pick(cfg, "name", default=fallback_name)),
        layers=int(_pick(cfg, "layers", "n_layers", "num_layers", default=2)),
        hidden=hidden,
        ffn=int(_pick(cfg, "ffn", "d_ff", "ffn_hidden", default=hidden * 4)),
        heads=int(_pick(cfg, "heads", "n_heads", "num_heads", default=4)),
        vocab=int(_pick(cfg, "vocab", "vocab_size", default=1024)),
        batch=int(_pick(cfg, "batch", "batch_size", "micro_batch", default=4)),
        seq_len=int(_pick(cfg, "seq_len", "max_length", "context", default=64)),
        lr=float(_pick(cfg, "lr", "learning_rate", default=1e-3)),
        label_smoothing=float(_pick(cfg, "label_smoothing", default=0.0)),
        weight_decay=float(_pick(cfg, "weight_decay", default=0.0)),
        dropout=float(_pick(cfg, "dropout", default=0.0)),
        warmup_steps=int(_pick(cfg, "warmup_steps", default=0)),
        clip_norm=float(_pick(cfg, "clip_norm", default=0.0)),
        enc_layers=int(_pick(cfg, "enc_layers", default=0)),
        src_seq_len=int(_pick(cfg, "src_seq_len", default=0)),
        lr_schedule=str(_pick(cfg, "lr_schedule", default="inv_sqrt")),
        total_steps=int(_pick(cfg, "total_steps", default=0)),
        min_lr_ratio=float(_pick(cfg, "min_lr_ratio", default=0.1)),
        optimizer=str(_pick(cfg, "optimizer", default="adam")),
        muon_lr_mult=float(_pick(cfg, "muon_lr_mult", default=20.0)),
        muon_momentum=float(_pick(cfg, "muon_momentum", default=0.95)),
        muon_ns_steps=int(_pick(cfg, "muon_ns_steps", default=5)),
    )


def _dict_to_pipeline_spec(cfg: dict[str, Any], *, fallback_name: str):
    from ygaraty.training.lan_1f1b_transformer import PipelineModelSpec

    hidden = int(_pick(cfg, "hidden", "d_model", default=768))
    return PipelineModelSpec(
        name=str(_pick(cfg, "name", default=fallback_name)),
        layers=int(_pick(cfg, "layers", "n_layers", "num_layers", default=12)),
        hidden=hidden,
        ffn=int(_pick(cfg, "ffn", "d_ff", "ffn_hidden", default=hidden * 4)),
        heads=int(_pick(cfg, "heads", "n_heads", "num_heads", default=12)),
        vocab=int(_pick(cfg, "vocab", "vocab_size", default=8192)),
        micro_batch=int(_pick(cfg, "micro_batch", "batch", "batch_size", default=4)),
        seq_len=int(_pick(cfg, "seq_len", "max_length", "context", default=128)),
        num_microbatches=int(_pick(cfg, "num_microbatches", "microbatches", default=4)),
        lr=float(_pick(cfg, "lr", "learning_rate", default=3e-4)),
    )


def _split_file_and_symbol(ref: str | Path) -> tuple[Path, str | None]:
    raw = str(ref)
    if ":" in raw:
        candidate, sym = raw.rsplit(":", 1)
        if candidate.endswith(".py"):
            return Path(candidate), sym
    return Path(raw), None


def load_recipe_file(ref: str | Path) -> LoadedRecipe:
    """Load a training recipe from a ``.json``, ``.toml``, or ``.py[:symbol]`` file."""
    path, symbol = _split_file_and_symbol(ref)
    if not path.is_file():
        raise FileNotFoundError(f"Recipe file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"JSON recipe {path} must be a top-level object")
        return LoadedRecipe(
            source=path.resolve(),
            kind=str(data.get("kind", "declarative" if isinstance(data.get("layers"), list) else "causal_lm")),
            name=str(data.get("name", path.stem)),
            config=data,
        )

    if suffix == ".toml":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return LoadedRecipe(
            source=path.resolve(),
            kind=str(data.get("kind", "declarative" if isinstance(data.get("layers"), list) else "causal_lm")),
            name=str(data.get("name", path.stem)),
            config=data,
        )

    if suffix == ".py":
        mod_name = f"_ygaraty_user_recipe_{abs(hash(str(path.resolve())))}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load Python recipe file: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)

        if symbol:
            if not hasattr(module, symbol):
                raise AttributeError(
                    f"Recipe file {path} does not define symbol {symbol!r}"
                )
            obj = getattr(module, symbol)
        else:
            obj = None
            for default_name in (
                "build_model",
                "MODEL",
                "build_recipe",
                "build_spec",
                "build_tape",
                "RECIPE",
                "SPEC",
            ):
                if hasattr(module, default_name):
                    obj = getattr(module, default_name)
                    break
            if obj is None:
                raise AttributeError(
                    f"Python recipe {path} must define one of "
                    "build_model, MODEL, build_recipe, build_spec, build_tape, RECIPE, or SPEC "
                    "(or specify path/to/file.py:symbol)"
                )

        from ygaraty.spec import ModelSpec

        if isinstance(obj, ModelSpec):
            cfg = obj.to_dict()
        elif isinstance(obj, dict):
            cfg = obj
        else:
            cfg = {}
        return LoadedRecipe(
            source=path.resolve(),
            kind=str(cfg.get("kind", "declarative" if isinstance(cfg.get("layers"), list) else "python")),
            name=str(cfg.get("name", path.stem)),
            config=cfg,
            python_obj=obj,
        )

    raise ValueError(
        f"Unsupported recipe file extension {suffix!r} for {path} "
        "(expected .json, .toml, or .py)"
    )
