# Distributed Training

From the perspective of the Ygaraty framework, **training is a differentiable `ShapeTape` workload**. Any model — Transformer, Llama-style LLM, Encoder-Decoder seq2seq, ConvNet, or custom multi-loss DAG — is described explicitly in a `.json`, `.toml`, or Python `ModelSpec` file, compiled onto `ShapeTape`, differentiated via reverse-mode autodiff (`tape.backward(loss)`), and lowered into a whole-tensor `StepPlan` (for Metal, Vulkan, ROCm/HIP) or tiled `Task` DAG (for WebGPU / CPU).

```{mermaid}
flowchart LR
    R["Declarative Recipe (.json / .toml / ModelSpec)"] --> S["build_shape_tape_from_spec (ShapeTape + Wires + StageBoundary)"]
    S --> B["tape.backward(loss) (Reverse-Mode Autodiff)"]
    B --> SP["lower_shape_tape_to_step_plan (Tasks + AdamW / Muon / SGD)"]
    S --> CP["profile_shape_tape_blocks & plan_blocks_to_stages (DP)"]
    SP --> EX["NativeTrainingExecutor (gpu_runtime.h: Metal / Vulkan / HIP) + WebGPU / CPU"]
    CP --> EX
    EX --> D["--distribution {local, diloco, pipeline} (+ orthogonal plan / serve)"]
```

## How Training Maps onto Framework Primitives

1. **Explicit model + loss + optimizer (`ModelSpec` / JSON / TOML):** Every layer (`embedding`, `linear`, `rms_norm`, `layer_norm`, `rope`, `mha_causal`, `mha_cross`, `conv2d`, `pool2d`, `silu`, `relu`, `residual`, `parallel`, `repeat`), every wire (`in`/`as`, weight tying `tie`), every loss (`cross_entropy`, `mse`, `sum`, or multi-loss lists), and the optimizer (`adamw`, `muon`, `sgd`) are declared explicitly in a user-owned recipe file.
2. **Graph differentiation (`tape.backward(loss)`):** Reverse-mode autodiff appends gradient nodes directly onto the same `ShapeTape` — including automatic differentiation through first-class collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `p2p_send`, `p2p_recv`).
3. **Whole-tensor `StepPlan` lowering (`lower_shape_tape_to_step_plan`):** Forward nodes, backward nodes, gradient clipping, and optimizer updates (`AdamW`, `Muon`, or `SGD`) are compiled once into a resident GPU arena schedule executed by `NativeTrainingExecutor` over the unified `gpu_runtime.h` ABI.
4. **Generic block profiling & stage slicing (`cost.py` + `partition.py`):** `profile_shape_tape_blocks()` measures FLOPs, parameter bytes, activation bytes, and inter-stage boundary bytes directly from `ShapeTape` — allowing `plan_blocks_to_stages()` and `slice_shape_tape_stage()` to partition **any** architecture (not just Transformers) across heterogeneous GPUs.

## Unified CLI: `--recipe` + `--distribution`

Model definition, parallelism strategy, dry-run planning, and worker session hosting are orthogonal:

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
