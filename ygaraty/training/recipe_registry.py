"""Unified training recipe registry.

Allows training runners and CLIs to resolve any `ShapeTape`-backed training
recipe (`convnet`, `transformer`, `causal_tape`, `mlp`) by name from one
registry rather than hardcoding model-specific imports.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_RECIPES: dict[str, Callable[..., Any]] = {}
_INITIALIZED = False


def register_recipe(name: str, factory: Callable[..., Any]) -> None:
    _RECIPES[name.strip().lower()] = factory


def list_recipes() -> tuple[str, ...]:
    _ensure_builtins()
    return tuple(sorted(_RECIPES))


def get_recipe(name: str) -> Callable[..., Any]:
    _ensure_builtins()
    key = name.strip().lower()
    if key not in _RECIPES:
        raise KeyError(
            f"Unknown training recipe {name!r}; available: {', '.join(sorted(_RECIPES))}"
        )
    return _RECIPES[key]


def _ensure_builtins() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True

    def _convnet(**kwargs: Any) -> Any:
        from ygaraty.training.convnet_webgpu import ConvNetRecipe

        return ConvNetRecipe(**kwargs)

    def _transformer(**kwargs: Any) -> Any:
        from ygaraty.training.transformer import TransformerRecipe

        return TransformerRecipe(**kwargs)

    def _causal_tape(**kwargs: Any) -> Any:
        from ygaraty.training.transformer_graph import (
            build_causal_transformer_tape,
        )

        return build_causal_transformer_tape(**kwargs)

    def _mlp(**kwargs: Any) -> Any:
        from ygaraty.training.mlp import MLPRecipe

        return MLPRecipe(**kwargs)

    register_recipe("convnet", _convnet)
    register_recipe("transformer", _transformer)
    register_recipe("causal_tape", _causal_tape)
    register_recipe("mlp", _mlp)
