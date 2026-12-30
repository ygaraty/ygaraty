# Ygaraty Tutorial: Building Distributed Workloads on `Tape` & `ShapeTape`

Ygaraty is a **general distributed computing framework for heterogeneous GPUs** (Apple Metal, Linux Vulkan, AMD ROCm/HIP, and browser WebGPU). **Inference and training are user-level workloads** built on the same graph IR, compiler, memory arena, and planners.

This tutorial walks through:
1. Building and executing a differentiable `Tape` graph
2. Adding distributed collectives (`all_reduce`, `p2p_send/recv`) to a `Tape`
3. Compiling a Transformer training graph with `mha_causal`, `Muon`/`AdamW`, and Alpa planning
4. Adding a new inference model using **only a `ShapeTape` recipe** (no custom lowerer, arena, or server)
5. Running distributed inference and training across machines
6. Understanding what each executor/agent can run today

---

## Prerequisites

```sh
git clone https://github.com/ygaraty/ygaraty.git
cd ygaraty
python3.12 -m venv venv && source venv/bin/activate
pip install -e ".[server,prepare]"
```

Verify your local GPUs and toolchains:

```sh
ygaraty doctor
```

---

## Part 1 · Your First Differentiable `Tape` Graph

Every workload in Ygaraty starts as a computation graph recorded on a `Tape` (explicit NumPy arrays) or `ShapeTape` (shape-only declarations for large graphs).

```python
from ygaraty.compiler import (
    Tape,
    admit_plan,
    bounded_reductions,
    split,
    with_optimizer,
)
from ygaraty.runtime.local import execute_plan

# 1. Record forward computation
tape = Tape()
x = tape.input("x", [[1.0, 2.0]])
w = tape.parameter("w", [[0.1], [0.2]])
y = tape.matmul(x, w)
loss = tape.sum(y)

# 2. Explicit reverse-mode autodiff
tape.backward(loss)

# 3. Lower to a transport-independent Task DAG + optimizer + memory admission
tasks = split(tape, tile_size=2)
tasks, updated = with_optimizer(
    tasks,
    tape.shapes,
    tape.parameters,
    tape.gradients,
    tile_size=2,
    learning_rate=0.05,
    optimizer="sgd",
)
tasks = bounded_reductions(tasks, fan_in=8)
peak_bytes = admit_plan(tasks, tape.shapes, budget=1 << 20)

# 4. Execute locally on CPU (or ship the same Task DAG to GPU workers)
result = execute_plan(tasks, tape.values, [loss, updated["w"]])
print("loss:", result[loss], "updated w:", result[updated["w"]], "peak:", peak_bytes)
```

---

## Part 2 · Distributed Graphs with First-Class Tape Collectives

Collectives (`copy_to_parallel_region`, `all_reduce`, `reduce_scatter`, `all_gather`, `p2p_send`, `p2p_recv`) are first-class `Tape` ops that **differentiate automatically** in `Tape.backward()` and execute through `execute_plan(..., collective=...)`:

```python
import numpy as np
from ygaraty.compiler.graph.plan import split
from ygaraty.compiler.graph.tape import Tape
from ygaraty.runtime.local import execute_plan
from ygaraty.training.collectives import CollectiveGroup

# Tensor-parallel style linear layer: copy input -> local matmul -> all_reduce
tape = Tape()
x = tape.input("x", [[1.0, 2.0]])
w_shard = tape.parameter("w_shard", [[3.0], [4.0]])

h = tape.copy_to_parallel_region(x)
y = tape.all_reduce(tape.matmul(h, w_shard))
loss = tape.sum(y)
tape.backward(loss)

tasks = split(tape, tile_size=4)

# Run with a collective group (or world_size=1 when collective=None)
class ScaleAllReduce:
    def all_reduce(self, arr, op="sum"):
        return np.asarray(arr) * 2.0  # e.g. 2 identical ranks summed

out = execute_plan(tasks, tape.values, [loss, tape.gradients[w_shard]], collective=ScaleAllReduce())
print("distributed loss:", out[loss])
```

For multi-process / multi-machine TCP execution over `YGT1`, use `P2PChannel` and `NetworkCollectiveGroup` from `ygaraty.training.collectives` or the unified chunked RPC helpers (`send_chunked_msg`, `recv_chunked_msg`, `rpc_call`) in `ygaraty.training.tensor_transport`.

---

## Part 3 · Compiled Transformer Training (`ShapeTape` + `Muon` + Alpa Planner)

Fused causal attention (`mha_causal`), cross-attention (`mha_cross`), and stateless GPU dropout (`dropout`) are first-class differentiable ops on `ShapeTape`. Combined with `append_whole_tensor_optimizer()`, a full Transformer training step compiles from a pure forward graph:

```python
from ygaraty.compiler.graph.optimizer import append_whole_tensor_optimizer
from ygaraty.compiler.graph.plan import split
from ygaraty.compiler.planners.training_planner import DeviceMesh, GIB
from ygaraty.training.lan_1f1b_transformer import PipelineModelSpec, plan_pipeline_stages
from ygaraty.training.transformer_graph import build_causal_transformer_tape

# 1. Build a differentiable forward ShapeTape (no hand-written backward pass)
tape, hidden_out, loss = build_causal_transformer_tape(
    vocab=256,
    hidden=128,
    ffn=512,
    heads=4,
    layers=4,
    seq_len=32,
    batch=2,
    dropout=0.1,
)
tape.backward(loss)

# 2. Lower to whole-tensor Task schedule + hybrid Muon/AdamW + global L2 grad clip
tasks = split(tape, tile_size=1024)
params = {p: p for p in tape.parameters}
states = {
    "m": {p: f"m_{p}" for p in params},
    "v": {p: f"v_{p}" for p in params},
}
updates = append_whole_tensor_optimizer(
    tasks,
    tape.shapes,
    params,
    states,
    tape.gradients,
    learning_rate=3e-4,
    optimizer="muon",
    weight_decay=0.01,
    clip_norm=1.0,
)
print(f"Compiled {len(tasks)} tasks updating {len(updates)} tensors")

# 3. Partition stages across heterogeneous GPUs with Alpa Level-2 DP planner
spec = PipelineModelSpec(
    name="demo-4l", vocab=256, hidden=128, ffn=512, heads=4, layers=4,
    seq_len=32, micro_batch=2, num_microbatches=4,
)
meshes = [
    DeviceMesh("Apple-M5", num_devices=1, vram_bytes=24 * GIB, tflops=8.0),
    DeviceMesh("AMD-680M", num_devices=1, vram_bytes=16 * GIB, tflops=3.0),
]
print("Alpa stage layer ranges:", plan_pipeline_stages(spec, meshes))
```

You can also resolve built-in training recipes by name from the unified registry:

```python
from ygaraty.training.recipe_registry import get_recipe, list_recipes

print("Available recipes:", list_recipes())  # ('causal_tape', 'convnet', 'mlp', 'transformer')
tape, _, loss = get_recipe("causal_tape")(vocab=128, hidden=64, ffn=128, heads=4, layers=2, seq_len=16)
```

---

## Part 4 · Adding a New Inference Model (Only a `ShapeTape` File)

In Ygaraty, **a model never implements its own lowerer, arena, stage builder, or HTTP server**. If its layer ops are already covered by `ygaraty/compiler/stage_ir/`, you only write a `ShapeTape` recipe under `ygaraty/models/`:

```python
from ygaraty.compiler.graph.shapes import ShapeTape
from ygaraty.compiler.planners.gguf_planner import (
    GIB,
    WorkerProfile,
    extract_gguf_profile,
    plan_distributed_stages,
    plan_execution_dag,
)
from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image
from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
from ygaraty.models.pascal_tape import build_pascal_tape

# Example: describe a 12-logical-layer recurrent MoE model purely as a ShapeTape
manifest = {
    "paths": ["model.safetensors"],
    "config": {
        "n_prelude": 2, "n_core": 4, "n_coda": 2, "n_passes": 2,
        "hidden": 128, "intermediate": 256, "kv_heads": 2, "head_dim": 32,
        "vocab": 512, "experts": 8, "top_k": 2, "context": 2048,
    },
    "tensors": {},
}

# 1. Build ShapeTape (declares 12 persistent KV states via declare_state)
tape = build_pascal_tape(manifest, first=0, last=12, context=2048)

# 2. Lower to portable StageImageV2 (capability-driven dispatch + arena slot allocation)
stage_ir = lower_tape_to_stage_ir(tape, manifest, first=0, last=12, context=2048)
print("Arena reuse ratio:", stage_ir["arena"]["reuseRatio"])
print("Arena slot buffers:", stage_ir["arena"]["slotBuffers"])

# 3. Link for Metal or Vulkan (for any kernel registered in kernel_registry.py)
# linked_metal = link_stage_image(stage_ir, target="metal")
```

To split any GGUF/safetensors model across heterogeneous GPUs (optionally with dedicated vision/drafter nodes):

```python
profile = extract_gguf_profile(gguf_manifest, context=8192)
workers = [
    WorkerProfile(memory_budget_bytes=16 * GIB, bandwidth_gb_s=60.0, backend="vulkan", name="Radeon-680M"),
    WorkerProfile(memory_budget_bytes=24 * GIB, bandwidth_gb_s=155.0, backend="metal", name="Apple-M5"),
]
plan = plan_distributed_stages(profile, workers)
dag = plan_execution_dag(profile, workers, vision_bytes=900 << 20)
print("Parallel execution waves:", dag.to_dict()["waves"])
```

If a model requires a custom pull or launch entrypoint, register it in `ygaraty/serving/workload_registry.py` (`register_workload`) instead of editing `cli.py` or `launch.py`.

---

## Part 5 · Running Distributed Inference & Training via CLI

### Distributed Inference

```sh
# Single machine (auto-builds Metal/Vulkan engine, opens chat + OpenAI API)
ygaraty run qwen3.5-0.8b --open-chat

# Split across two SSH machines (exact-DP stage planning)
ygaraty run qwen3.8-27b --remote machine-a --remote machine-b --open-chat

# Pool two machines over LAN with --splits auto
ygaraty launch unsloth/Qwen4-35B-A3B-GGUF:IQ2_S --workers 2 --splits auto --lan --show-invite --open-chat
# On each worker:
ygaraty join --runtime native --slot 0
```

### Distributed Training

```sh
# Native Metal / Vulkan / ROCm HIP Transformer DiLoCo over chunked YGT1 TCP
ygaraty train diloco --recipe recipes/causal_lm_tiny.json --workers 2 --rounds 4 --local-steps 8

# Multi-stage 1F1B Pipeline Transformer
ygaraty train pipeline --recipe recipes/causal_lm_100m.json --num-stages 2 --stage 0

# Emit an Alpa-style cluster plan for any recipe file
ygaraty train plan --recipe recipes/causal_lm_100m.json

# Browser WebGPU + native contributor transactional DiLoCo
ygaraty train serve --recipe recipes/convnet_fashion_mnist.json --num-workers 2 --open-browser
ygaraty train contribute --url http://127.0.0.1:8000 --token <TOKEN> --backend auto

# Custom Python Tape recipe file (`.py` or `.py:symbol`)
ygaraty train --recipe recipes/custom_mlp_tape.py --workers 2 --rounds 2
```

---

## Part 6 · What Can Each Agent / Executor Run?

Not every executor runs every IR — Ygaraty has four complementary execution targets:

| Executor / Agent | IR Consumed | Supported Operations | Current Gaps / Notes |
| --- | --- | --- | --- |
| **`ygaraty-agent`** (`backends/native/agent/agent.c` + `packed_stage.inc`) | **`StageImageV2` / v1** (Metal & Vulkan) | **Any GPU compute shader program** (`YG_CMD_DISPATCH`, `YG_CMD_COPY`, `YG_CMD_FILL_ZERO`, `YG_CMD_DISPATCH_INDIRECT`, `YG_CMD_PUSH_4`, `indexed_dispatch`, `sample`, `stageRole="vision"`). Model-agnostic VM. | Does not execute classic `Task` DAG plans directly. |
| **`NativeTrainingExecutor`** (`backends/native/training/executor.py` — Metal, Vulkan, ROCm/HIP) | **Whole-tensor `Task` DAGs** | 31 point/reduction/attention/optimizer ops (`add`, `mul`, `relu`, `softmax`, `layer_norm`, `embedding`, `cross_entropy`, `mha_causal_fwd/bwd`, `mha_cross_fwd/bwd_*`, `dropout`, `adam_*`, `sgd`, `clip_gradient`, `sum_squares`, `inverse_norm`) + 8 conv ops + `matmul`, `add_many`, `assemble`. | Does not yet run LSTM/sequence/factorization ops or in-GPU collectives (collectives run at the Python/YGT1 TCP boundary). |
| **Browser WebGPU** (`backends/webgpu/browser/resident_training.mts` & `*_gpu.mts`) | **Tiled `Task` DAGs** (training) & JSON v3 (inference) | Resident GPU ConvNet/MLP/Transformer DiLoCo training + per-task fallback; browser WebGPU inference. | Does not execute fused `mha_causal_fwd`/`mha_cross_fwd` or native GPU collectives. |
| **CPU Reference Runtime** (`ygaraty/runtime/local.py` + `kernels.py`) | **Any classic `Task` DAG** | Broadest op set: dense, conv, factorization, sequence/LSTM, transformer, optimizer, **and all 6 Tape collective ops** (`all_reduce`, `copy_to_parallel_region`, `reduce_scatter`, `all_gather`, `p2p_send`, `p2p_recv`). | Reference/verification engine (NumPy CPU); does not run GPU-fused `mha_causal_fwd`/`mha_cross_fwd` or `StageImageV2`. |
