# Distributed Training

From the perspective of the Ygaraty framework, **training is a differentiable `ShapeTape` workload**. Any model — Transformer, Llama-style LLM, Encoder-Decoder seq2seq, ConvNet, MLP, or custom multi-loss DAG — is described explicitly in a `.json`, `.toml`, or Python `ModelSpec` file, compiled onto `ShapeTape`, differentiated via reverse-mode autodiff (`tape.backward(loss)`), and lowered into a whole-tensor `StepPlan` executed GPU-resident across **Metal**, **Vulkan**, **ROCm/HIP**, and **browser WebGPU** (all 4 backends generated from the same single-source kernel codegen in `kernel_codegen.py`), with portable CPU fallback.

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
| `--distribution diloco` | **Raw-TCP DiLoCo** (any recipe; local GPU/CPU steps $H$ + outer Nesterov momentum over chunked `YGT1` TCP with zero HTTP overhead; `--corpus`, `--data *.npz`, `--dataset`, or `--synthetic`) |
| `--distribution pipeline` | **Generic `ShapeTape` 1F1B Pipeline** (any recipe; on-GPU AdamW/Muon/SGD, true global L2 clipping, sparse active-row tied-weight sync + 1-hop Stage 0↔$S-1$ shortcut, multi-hop skip tensors, async P2P, sharded checkpoints/resume, and firewall-safe `--rendezvous` auto-wiring over `YGT1` TCP) |
| `ygaraty train plan` | **Orthogonal dry-run planner** — emits Alpa or generic `ShapeTape` block stage splits, VRAM, and throughput estimates |
| `ygaraty train serve` / `contribute` | **HTTP + Browser WebGPU DiLoCo** (any recipe; mixes browser WebGPU tabs running GPU-resident 37-op + 8-conv `f32` WGSL with native Metal/Vulkan/HIP/CPU workers over chunked `YGT1` HTTP streams up to 512 MiB, with transactional checkpoints & lease recovery) |

### Examples

```sh
# Local execution of a Llama-style recipe (RMSNorm + RoPE + SwiGLU + Muon)
ygaraty train --recipe recipes/llama_tiny.json --distribution local --rounds 2 --local-steps 4

# Local execution of an Encoder-Decoder seq2seq recipe (bidirectional encoder + CrossMHA + tied tok_emb)
ygaraty train --recipe recipes/transformer_translation.py --distribution local --rounds 1

# Recipe-agnostic DiLoCo over raw chunked YGT1 TCP (zero HTTP)
ygaraty train --recipe recipes/llama_tiny.py --distribution diloco --workers 2 --rounds 4 --local-steps 8 --corpus ./data --wire-dtype f16le
# On remote worker(s):
ygaraty train --recipe recipes/llama_tiny.py --distribution diloco --worker --host <COORDINATOR_IP> --port 19800 --local-steps 8

# Recipe-agnostic DiLoCo on custom .npz datasets (MSE, multi-loss, ConvNet, MLP, etc.)
ygaraty train --recipe my_model.json --distribution diloco --workers 2 --rounds 4 --data dataset.npz

# Multi-stage 1F1B Pipeline parallelism (any recipe, firewall-safe rendezvous, sparse tied sync + checkpoints)
ygaraty train --recipe recipes/translator_en_pt_60m.json --distribution pipeline --num-stages 3 --stage 0 --rendezvous-port 19850 --capacity 3.1 --wire-dtype f16le --corpus ./docs --checkpoint-dir runs/pipe-ckpt
ygaraty train --recipe recipes/translator_en_pt_60m.json --distribution pipeline --num-stages 3 --stage 1 --rendezvous <STAGE0_IP>:19850 --capacity 1.6 --wire-dtype f16le --corpus ./docs --checkpoint-dir runs/pipe-ckpt
ygaraty train --recipe recipes/translator_en_pt_60m.json --distribution pipeline --num-stages 3 --stage 2 --rendezvous <STAGE0_IP>:19850 --capacity 1.0 --wire-dtype f16le --corpus ./docs --checkpoint-dir runs/pipe-ckpt

# Dry-run heterogeneous placement planning (works for Transformers AND non-Transformers like ConvNets)
ygaraty train plan --recipe recipes/causal_lm_100m.json
ygaraty train plan --recipe recipes/convnet_fashion_mnist.json --devices-per-island 2 --stage-capacities 3.0,1.0

# Invite browser WebGPU tabs AND native GPU/CPU contributors to train ANY recipe over HTTP
ygaraty train serve --recipe recipes/llama_tiny.py --corpus ./data --num-workers 2 --local-steps 8 --rounds 10 --open-browser
ygaraty train contribute --url http://127.0.0.1:8766 --token <TOKEN> --backend auto
```

### Choosing Between Raw TCP DiLoCo and HTTP DiLoCo

- Use **`ygaraty train --recipe <file> --distribution diloco`** for LAN/cluster runs with native GPUs (Metal, Vulkan, HIP, CPU): zero HTTP overhead, compile-once resident GPU schedules, and per-machine `--local-steps` balancing over raw chunked `YGT1` TCP.
- Use **`ygaraty train serve --recipe <file>` + `ygaraty train contribute`** when you want **browser WebGPU contributors** alongside native GPUs, need HTTPS/proxy/tunnel traversal (`--share`), or want transactional checkpoints with lease-based worker replacement.

## Go Deeper

- [DiLoCo & 1F1B Pipeline Parallelism](distributed-training.md) — Recipe-agnostic browser WebGPU + native HTTP DiLoCo, raw-TCP DiLoCo, outer Nesterov synchronization, chunked `YGT1` streaming, and Alpa hybrid island planning.
- [Native GPU Training Kernels](native-training.md) — Single-source kernel codegen across Metal, Vulkan, ROCm/HIP, and WebGPU WGSL, unified `gpu_runtime.h` ABI, FP16-compute / FP32-accum mixed precision, and AdamW / Muon / SGD optimizers.
- [Declarative Recipes](recipes.md) — Complete schema for `.json`, `.toml`, and Python `ModelSpec` recipes.
