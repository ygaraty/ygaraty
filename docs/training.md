# Distributed Training

In Ygaraty, **training is a user-level workload** defined by an explicit declarative recipe (`.json`, `.toml`, or Python `ModelSpec`), lowered onto `ShapeTape`, differentiated via `tape.backward(loss)`, and compiled into a whole-tensor `StepPlan` (Metal, Vulkan, ROCm/HIP) or tiled `Task` DAG (WebGPU / CPU).

## Unified CLI: `--recipe` + `--distribution`

Model definition, parallelism strategy, session hosting, and dry-run planning are cleanly separated:

| Command / Flag | Role |
| :--- | :--- |
| `--recipe <file>` | **Model, loss & optimizer** (`.json`, `.toml`, or `.py[:symbol]`) |
| `--distribution local` | **In-process execution** of the compiled `StepPlan` (Metal/Vulkan/HIP or CPU) |
| `--distribution diloco` | **Data-parallel DiLoCo** (local GPU steps $H$ + outer Nesterov momentum over YGT1 TCP) |
| `--distribution pipeline` | **1F1B Pipeline parallelism** across heterogeneous stages over YGT1 TCP |
| `ygaraty train plan` | **Orthogonal dry-run planner** — emits Alpa or generic `ShapeTape` block stage splits, VRAM, and throughput estimates |
| `ygaraty train serve` / `contribute` | **Orthogonal session server** — generates join tokens so remote browser WebGPU or native GPU workers can join a training session |

### Examples

```sh
# Local execution of a Llama-style recipe (RMSNorm + RoPE + SwiGLU + Muon)
ygaraty train --recipe recipes/llama_tiny.json --distribution local --rounds 2 --local-steps 4

# Local execution of an Encoder-Decoder seq2seq recipe (bidirectional encoder + CrossMHA + tied tok_emb)
ygaraty train --recipe recipes/transformer_translation.py --distribution local --rounds 1

# Data-parallel DiLoCo across 2 machines over LAN
ygaraty train --recipe recipes/causal_lm_tiny.json --distribution diloco --workers 2 --rounds 4 --local-steps 8

# Multi-stage 1F1B Pipeline parallelism
ygaraty train --recipe recipes/causal_lm_100m.json --distribution pipeline --num-stages 2 --stage 0

# Dry-run heterogeneous placement planning (works for Transformers AND non-Transformers like ConvNets)
ygaraty train plan --recipe recipes/causal_lm_100m.json
ygaraty train plan --recipe recipes/convnet_fashion_mnist.json --devices-per-island 2 --stage-capacities 3.0,1.0

# Invite remote browser WebGPU or native contributors to a session
ygaraty train serve --recipe recipes/convnet_fashion_mnist.json --num-workers 2 --open-browser
ygaraty train contribute --url http://127.0.0.1:8000 --token <TOKEN> --backend auto
```

## Go Deeper

- [DiLoCo & 1F1B Pipeline Parallelism](distributed-training.md) — Outer Nesterov synchronization, heterogeneous local step balancing, 1F1B activation checkpointing, and Alpa hybrid island planning.
- [Native GPU Training Kernels](native-training.md) — Single-source kernel codegen across Metal, Vulkan, and ROCm/HIP, unified `gpu_runtime.h` ABI, FP16-compute / FP32-accum mixed precision, and AdamW / Muon / SGD optimizers.
- [Declarative Recipes](recipes.md) — Complete schema for `.json`, `.toml`, and Python `ModelSpec` recipes.
