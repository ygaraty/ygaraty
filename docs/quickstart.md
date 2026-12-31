# Quickstart

Get Ygaraty installed, verify your local GPU backends, and run your first framework graph, inference session, and training recipe in a few minutes.

## 1. Install

```sh
git clone https://github.com/ygaraty/ygaraty.git
cd ygaraty
python3.12 -m venv venv && source venv/bin/activate
pip install -e ".[server,prepare]"
```

Or use the release installer:

```sh
curl -fsSL https://raw.githubusercontent.com/ygaraty/ygaraty/main/install.sh | bash
```

Verify available GPU toolchains (Apple Metal, Linux Vulkan, AMD ROCm/HIP, WebGPU):

```sh
ygaraty doctor
```

## 2. Author & Compile a Graph (`ModelSpec` → `ShapeTape`)

Every workload in Ygaraty starts as a computation graph on `Tape` or `ShapeTape`. You can author models with the typed Python DSL (`ygaraty.spec`) or an equivalent `.json`/`.toml` file:

```python
from ygaraty.spec import (
    Activation, AdamW, CausalMHA, CrossEntropy, Embedding,
    Input, ModelSpec, Parallel, RMSNorm, Repeat, Residual, RoPE, Linear,
)

model = ModelSpec(
    name="llama-tiny",
    inputs={"tokens": Input((2, 32), dtype="int32"), "targets": Input((2, 32), dtype="int32")},
    layers=[
        Embedding(vocab=512, dim=64, input="tokens", name="tok_emb"),
        Repeat(2, prefix="l", layers=[
            Residual([RMSNorm(name="norm1"), RoPE(heads=4), CausalMHA(heads=4, name="attn")]),
            Residual([
                RMSNorm(name="norm2"),
                Parallel([
                    [Linear(192, bias=False, name="w_gate"), Activation("silu")],
                    [Linear(192, bias=False, name="w_up")],
                ], merge="mul"),
                Linear(64, bias=False, name="w_down"),
            ]),
        ]),
        RMSNorm(name="norm_f"),
        Linear(512, bias=False, name="lm_head"),
    ],
    loss=CrossEntropy(targets="targets"),
    optimizer=AdamW(lr=1e-3),
)

compiled = model.compile(backward=True)
print("Parameters:", compiled.summary["num_parameters"], "Nodes:", len(compiled.tape.nodes))
```

## 3. Run Training from a Recipe File

Run any declarative `.json`, `.toml`, or `.py` recipe locally, across DiLoCo workers, or across 1F1B pipeline stages:

```sh
# Local execution on Metal / Vulkan / HIP (or CPU fallback)
ygaraty train --recipe recipes/llama_tiny.json --distribution local --rounds 1 --local-steps 4

# Dry-run heterogeneous cluster placement plan (works for Transformers, ConvNets, MLPs, etc.)
ygaraty train plan --recipe recipes/causal_lm_100m.json
ygaraty train plan --recipe recipes/convnet_fashion_mnist.json --devices-per-island 2

# Data-parallel DiLoCo across multiple machines
ygaraty train --recipe recipes/causal_lm_tiny.json --distribution diloco --workers 2 --rounds 4
```

See [Training](training.md) and [Declarative Recipes](recipes.md) for full details.

## 4. Run Distributed Inference

Run open-weight models on one machine or split across multiple heterogeneous GPUs with a built-in web chat and OpenAI-compatible `/v1` API:

```sh
# Single machine with web chat + OpenAI API
ygaraty run qwen3.5-0.8b --open-chat

# Pool two heterogeneous laptops over LAN with automatic stage splitting
ygaraty launch unsloth/Qwen3.5-9B-GGUF:Q4_K_M --workers 2 --splits auto --lan --show-invite --open-chat
# On each worker:
ygaraty join --runtime native --slot 0
```

See [Distributed Inference](inference.md) and [OpenAI-Compatible API](api.md) for client setup.
