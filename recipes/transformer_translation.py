"""Educational Python ModelSpec version of `recipes/transformer_translation.json`.

Demonstrates a full Encoder-Decoder sequence-to-sequence Transformer built
purely as a declarative DAG — with zero hardcoded model classes:
  - Bidirectional encoder self-attention (`CrossMHA` attending `e_norm1` to itself)
  - Named wire `enc_out` passed into decoder cross-attention (`CrossMHA(kv="enc_out")`)
  - Rotary position embeddings (`RoPE`) on both encoder and decoder streams
  - 3-way tied embeddings (`tok_emb` shared across encoder input, decoder input, and `lm_head`)

Run with:
    ygaraty train --recipe recipes/transformer_translation.py --distribution local --rounds 1
    python recipes/transformer_translation.py
"""

from __future__ import annotations

from ygaraty.spec import (
    Activation,
    AdamW,
    CausalMHA,
    CrossEntropy,
    CrossMHA,
    Embedding,
    Input,
    LayerNorm,
    Linear,
    ModelSpec,
    Repeat,
    Residual,
    RoPE,
)


def build_model() -> ModelSpec:
    return ModelSpec(
        name="tiny-translation-transformer",
        inputs={
            "src_tokens": Input((2, 8), dtype="int32"),
            "tgt_tokens": Input((2, 8), dtype="int32"),
            "targets": Input((2, 8), dtype="int32"),
        },
        layers=[
            # --- Encoder ---
            Embedding(vocab=16, dim=8, input="src_tokens", name="tok_emb"),
            RoPE(heads=2, theta=10000.0),
            Repeat(
                1,
                prefix="e",
                layers=[
                    # Bidirectional self-attention (no causal mask)
                    Residual(
                        [
                            LayerNorm(eps=1e-5, name="ln1", wire_out="e_norm1"),
                            CrossMHA(
                                heads=2,
                                inputs=("e_norm1", "e_norm1"),
                                name="self_attn",
                            ),
                        ]
                    ),
                    Residual(
                        [
                            LayerNorm(eps=1e-5, name="ln2"),
                            Linear(16, bias=False, name="ffn_up"),
                            Activation("relu"),
                            Linear(8, bias=False, name="ffn_down"),
                        ]
                    ),
                ],
            ),
            LayerNorm(eps=1e-5, name="enc_ln_f", wire_out="enc_out"),
            # --- Decoder (tied to `tok_emb`, cross-attending to `enc_out`) ---
            Embedding(vocab=16, dim=8, input="tgt_tokens", tie="tok_emb"),
            RoPE(heads=2, theta=10000.0),
            Repeat(
                1,
                prefix="d",
                layers=[
                    Residual(
                        [
                            LayerNorm(eps=1e-5, name="ln1"),
                            CausalMHA(heads=2, name="self_attn"),
                        ]
                    ),
                    Residual(
                        [
                            LayerNorm(eps=1e-5, name="ln2"),
                            CrossMHA(heads=2, kv="enc_out", name="cross_attn"),
                        ]
                    ),
                    Residual(
                        [
                            LayerNorm(eps=1e-5, name="ln3"),
                            Linear(16, bias=False, name="ffn_up"),
                            Activation("relu"),
                            Linear(8, bias=False, name="ffn_down"),
                        ]
                    ),
                ],
            ),
            LayerNorm(eps=1e-5, name="dec_ln_f"),
            Linear(16, bias=False, tie="tok_emb", name="lm_head"),
        ],
        loss=CrossEntropy(targets="targets", label_smoothing=0.0),
        optimizer=AdamW(lr=0.0005, weight_decay=0.0, clip_norm=0.0),
    )


if __name__ == "__main__":
    compiled = build_model().compile(backward=True)
    print(
        f"{compiled.name}: {len(compiled.parameters)} param tensors, "
        f"{compiled.summary['num_parameters']:,} parameters, "
        f"{len(compiled.tape.nodes)} ShapeTape nodes"
    )
