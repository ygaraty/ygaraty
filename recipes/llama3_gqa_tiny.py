"""Llama-3 / Qwen-style GQA + post-projection RoPE tiny recipe.

Demonstrates Grouped-Query Attention (`heads=8, kv_heads=2`, 4:1 ratio) with
true post-projection RoPE on Q and K (`rope_theta=500000.0`, leaving V unrotated),
RMSNorm, SwiGLU FFN, tied embeddings, and native Muon + AdamW.

Run with:
    ygaraty train --recipe recipes/llama3_gqa_tiny.py --distribution local --rounds 1
    ygaraty train --recipe recipes/llama3_gqa_tiny.py --distribution diloco --workers 2 --rounds 2 --synthetic
    ygaraty train --recipe recipes/llama3_gqa_tiny.py --distribution pipeline --num-stages 2 --stage 0 --rendezvous-port 19850 --synthetic
"""

from __future__ import annotations

from ygaraty.spec import (
    Activation,
    CausalMHA,
    CrossEntropy,
    Embedding,
    Input,
    Linear,
    ModelSpec,
    Muon,
    Parallel,
    RMSNorm,
    Repeat,
    Residual,
)


def build_model() -> ModelSpec:
    return ModelSpec(
        name="llama3-gqa-tiny",
        inputs={
            "tokens": Input((2, 32), dtype="int32"),
            "targets": Input((2, 32), dtype="int32"),
        },
        layers=[
            Embedding(vocab=512, dim=64, input="tokens", name="tok_emb"),
            Repeat(
                2,
                prefix="l",
                layers=[
                    # Pre-RMSNorm + GQA (8 Q heads, 2 KV heads) with post-projection RoPE on Q & K
                    Residual(
                        [
                            RMSNorm(eps=1e-5, name="norm1"),
                            CausalMHA(
                                heads=8,
                                kv_heads=2,
                                rope_theta=500000.0,
                                name="attn",
                            ),
                        ]
                    ),
                    # Pre-RMSNorm + SwiGLU FFN
                    Residual(
                        [
                            RMSNorm(eps=1e-5, name="norm2"),
                            Parallel(
                                [
                                    [
                                        Linear(192, bias=False, name="w_gate"),
                                        Activation("silu"),
                                    ],
                                    [Linear(192, bias=False, name="w_up")],
                                ],
                                merge="mul",
                            ),
                            Linear(64, bias=False, name="w_down"),
                        ]
                    ),
                ],
            ),
            RMSNorm(eps=1e-5, name="norm_f"),
            Linear(512, bias=False, tie="tok_emb", name="lm_head"),
        ],
        loss=CrossEntropy(targets="targets", label_smoothing=0.0),
        optimizer=Muon(lr=0.001, muon_lr_mult=10.0, muon_momentum=0.95, muon_ns_steps=5),
    )


if __name__ == "__main__":
    compiled = build_model().compile(backward=True)
    print(
        f"{compiled.name}: {len(compiled.parameters)} param tensors, "
        f"{compiled.summary['num_parameters']:,} parameters, "
        f"heads={compiled.summary['heads']}, kv_heads={compiled.summary['kv_heads']}, "
        f"{len(compiled.tape.nodes)} ShapeTape nodes"
    )
