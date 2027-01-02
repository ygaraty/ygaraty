# Declarative Recipes

In Ygaraty, models are **user-owned recipe files** passed on the command line via `--recipe <file>` — never hidden presets. Recipes can be written in **JSON**, **TOML**, or **Python** (`ModelSpec`), and all three compile through the exact same `ShapeTape` compiler (`ygaraty/compiler/graph/declarative.py`).

## Bundled Example Recipes (`recipes/`)

| Recipe | Architecture | Highlights |
| :--- | :--- | :--- |
| `recipes/llama_tiny.json` & `.py` | Llama-style Causal LM | `RMSNorm` + `RoPE` + `CausalMHA` + `SwiGLU` (`parallel(merge="mul")`) + `Muon` |
| `recipes/llama3_gqa_tiny.py` | Llama-3 / Qwen-style GQA Causal LM | `CausalMHA(heads=8, kv_heads=2, rope_theta=500000.0)` (4:1 GQA + post-projection RoPE on Q/K) + `RMSNorm` + `SwiGLU` + tied `tok_emb` + `Muon` |
| `recipes/causal_lm_tiny.json` & `custom_lm_spec.py` | Pre-LN Causal LM (2L) | `LayerNorm` + `CausalMHA` + ReLU FFN + `AdamW` |
| `recipes/causal_lm_100m.json` | 100M Causal LM (12L) | 12-layer pipeline/Alpa planning target (`num_microbatches: 4`) |
| `recipes/transformer_translation.json` & `.py` | Encoder-Decoder Seq2Seq | Bidirectional encoder (`mha_cross` on `e_norm1`), `enc_out` wire, `RoPE`, 3-way tied `tok_emb` |
| `recipes/convnet_fashion_mnist.json` & `.py` | 3-Layer ConvNet | `conv2d` + `maxpool2d` + `avgpool2d` + `linear` + `Muon` |

Every `.py` recipe in `recipes/` is verified 1-to-1 identical to its `.json` counterpart and can be run directly (`python recipes/llama_tiny.py`) to inspect parameter counts and `ShapeTape` node counts.

## Declarative JSON Schema

A recipe declares four explicit sections: `inputs`, `layers`, optional `loss` (omit for inference-only graphs), and optional `optimizer`:

```json
{
  "name": "llama-tiny",
  "inputs": {
    "tokens": { "dtype": "int32", "shape": [2, 32] },
    "targets": { "dtype": "int32", "shape": [2, 32] }
  },
  "layers": [
    { "op": "embedding", "input": "tokens", "vocab": 512, "dim": 64, "name": "tok_emb" },
    {
      "repeat": 2,
      "prefix": "l",
      "layers": [
        {
          "op": "residual",
          "layers": [
            { "op": "rms_norm", "eps": 1e-5, "name": "norm1" },
            { "op": "rope", "heads": 4, "theta": 10000.0 },
            { "op": "mha_causal", "heads": 4, "name": "attn" }
          ]
        },
        {
          "op": "residual",
          "layers": [
            { "op": "rms_norm", "eps": 1e-5, "name": "norm2" },
            {
              "op": "parallel",
              "merge": "mul",
              "branches": [
                [
                  { "op": "linear", "out": 192, "bias": false, "name": "w_gate" },
                  { "op": "silu" }
                ],
                [
                  { "op": "linear", "out": 192, "bias": false, "name": "w_up" }
                ]
              ]
            },
            { "op": "linear", "out": 64, "bias": false, "name": "w_down" }
          ]
        }
      ]
    },
    { "op": "rms_norm", "eps": 1e-5, "name": "norm_f" },
    { "op": "linear", "out": 512, "bias": false, "name": "lm_head" }
  ],
  "loss": { "op": "cross_entropy", "targets": "targets" },
  "optimizer": { "kind": "muon", "lr": 0.001, "muon_lr_mult": 10.0 }
}
```

## Named Wires, Weight Tying & Stage Boundaries

- **Named wires (`in` / `as`):** bind any layer output with `"as": "enc_out"` and consume it anywhere downstream with `"in": "enc_out"` or `"in": ["a", "b"]` (for `add`, `mul`, `concat_columns`, `mha_cross`).
- **Grouped-Query Attention (`kv_heads`) & post-projection RoPE (`rope_theta`):** set `"kv_heads": 2` on `mha_causal` / `mha_cross` (any divisor of `heads`; `kv_heads=1` gives MQA) and `"rope_theta": 500000.0` on `mha_causal` to rotate Q and K after projection (leaving V unrotated) with arbitrary sequence length $T$ and head dimension $D_h \le 128$ on the tiled FlashAttention fast path.
- **Weight tying (`tie`):** set `"tie": "tok_emb"` on `embedding` or `linear` to reuse an existing parameter tensor (automatically transposing `(V, D)` → `(D, V)` for tied output projections).
- **Stage boundaries (`stage_boundary`):** insert `{"op": "stage_boundary", "name": "stage0"}` to control pipeline cut-points explicitly (in addition to automatic boundaries emitted after every `repeat` iteration).

## Python Recipes (`--recipe path/to/file.py[:symbol]`)

A Python recipe file can expose `build_model() -> ModelSpec` or `MODEL = ModelSpec(...)` (or target a specific symbol via `my_file.py:my_model`), and works identically across `ygaraty train`, `plan`, and `serve`.
