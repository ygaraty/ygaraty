"""Example typed Python ModelSpec recipe passed via `--recipe recipes/custom_lm_spec.py`."""

from __future__ import annotations

from ygaraty.spec import (
    Activation,
    AdamW,
    CausalMHA,
    CrossEntropy,
    Embedding,
    Input,
    LayerNorm,
    Linear,
    ModelSpec,
    Repeat,
    Residual,
)


def build_model() -> ModelSpec:
    return ModelSpec(
        name="custom-spec-lm",
        inputs={
            "tokens": Input((4, 64), dtype="int32"),
            "targets": Input((4, 64), dtype="int32"),
        },
        layers=[
            Embedding(vocab=1024, dim=128, input="tokens", name="tok_emb"),
            Repeat(
                2,
                prefix="l",
                layers=[
                    Residual([LayerNorm(name="ln1"), CausalMHA(heads=4, name="attn")]),
                    Residual(
                        [
                            LayerNorm(name="ln2"),
                            Linear(512, bias=False, name="ffn_up"),
                            Activation("relu"),
                            Linear(128, bias=False, name="ffn_down"),
                        ]
                    ),
                ],
            ),
            LayerNorm(name="ln_f"),
            Linear(1024, bias=False, name="lm_head"),
        ],
        loss=CrossEntropy(targets="targets"),
        optimizer=AdamW(lr=1e-3, weight_decay=0.01, clip_norm=1.0),
    )
