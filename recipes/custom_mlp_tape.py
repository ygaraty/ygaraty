"""Example custom Python Tape training recipe passed via `--recipe recipes/custom_mlp_tape.py`."""

from __future__ import annotations

from ygaraty.training.mlp import MLPRecipe


def build_recipe(*, learning_rate: float | None = None) -> MLPRecipe:
    return MLPRecipe(
        {"inputs": 784, "hidden": [128, 64], "classes": 10},
        learning_rate=0.01 if learning_rate is None else learning_rate,
    )
