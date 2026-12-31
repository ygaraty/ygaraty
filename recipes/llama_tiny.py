"""Educational Python ModelSpec version of `recipes/llama_tiny.json`.

Demonstrates a modern Llama-style causal language model built purely from
Ygaraty's typed declarative primitives:
  - RMSNorm (no bias)
  - RoPE (rotary position embeddings, zero extra parameters)
  - Fused causal multi-head attention (`CausalMHA`)
  - SwiGLU feed-forward block (`Parallel(..., merge="mul")` with `silu`)
  - Token-level `CrossEntropy` loss and `Muon` optimizer

Run with:
    ygaraty train --recipe recipes/llama_tiny.py --distribution local --rounds 1
    python recipes/llama_tiny.py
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
    RoPE,
)


def build_model() -> ModelSpec:
    return ModelSpec(
        name="llama-tiny",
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
                    # Pre-RMSNorm + RoPE + Causal Self-Attention
                    Residual(
                        [
                            RMSNorm(eps=1e-5, name="norm1"),
                            RoPE(heads=4, theta=10000.0),
                            CausalMHA(heads=4, name="attn"),
                        ]
                    ),
                    # Pre-RMSNorm + SwiGLU FFN: (silu(x @ W_gate) * (x @ W_up)) @ W_down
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
            Linear(512, bias=False, name="lm_head"),
        ],
        loss=CrossEntropy(targets="targets", label_smoothing=0.0),
        optimizer=Muon(lr=0.001, muon_lr_mult=10.0, muon_momentum=0.95, muon_ns_steps=5),
    )


if __name__ == "__main__":
    compiled = build_model().compile(backward=True)
    print(
        f"{compiled.name}: {len(compiled.parameters)} param tensors, "
        f"{compiled.summary['num_parameters']:,} parameters, "
        f"{len(compiled.tape.nodes)} ShapeTape nodes"
    )
