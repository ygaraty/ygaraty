# Distributed Inference

In Ygaraty, **inference is a user-level workload** compiled from a `ShapeTape` graph into a portable `StageImageV2` program with liveness-based memory arena aliasing and executed by the shared `ygaraty-agent` (Apple Metal, Linux Vulkan) or WebGPU runtime.

## Running Open-Weight Models

### Single Machine

```sh
# Pull and run a model with built-in web chat + OpenAI-compatible /v1 API
ygaraty run qwen3.5-0.8b --open-chat

# Run a quantized GGUF model directly from Hugging Face
ygaraty run unsloth/Qwen3.5-9B-GGUF:Q4_K_M --open-chat
```

### Split Across Heterogeneous GPUs (LAN or SSH)

Ygaraty's exact-DP planner (`compiler/planners/gguf_planner.py`) inspects each worker's available GPU memory and memory bandwidth to compute optimal uneven layer splits automatically:

```sh
# Pool two heterogeneous laptops over LAN with automatic stage splitting
ygaraty launch unsloth/Qwen3.5-9B-GGUF:Q4_K_M \
  --workers 2 --splits auto --lan --show-invite --open-chat

# On each worker machine:
ygaraty join --runtime native --slot 0
```

Or split directly across SSH remotes:

```sh
ygaraty run qwen3.8-27b --remote machine-a --remote machine-b --open-chat
```

See [Daily Use & Sessions](daily-use.md), [OpenAI-Compatible API](api.md), and [SSH Remotes](ssh.md) for full workflows.

## Adding a New Inference Model ("The Ygaraty Way")

Adding a new model architecture to Ygaraty never requires writing a new HTTP server, C worker, or memory arena:

1. **Author a `ShapeTape` file** in `ygaraty/models/<model>_tape.py` using `declare_state()` (for KV caches or recurrent states) and `tape.op(...)` (referencing ops registered in `compiler/stage_ir/op_registry.py` and `kernel_registry.py`).
2. **Lower & link** through the shared pipeline:
   ```python
   from ygaraty.compiler.stage_ir.tape_inference import lower_tape_to_stage_ir
   from ygaraty.compiler.stage_ir.kernel_registry import link_stage_image

   stage_ir = lower_tape_to_stage_ir(tape, manifest, first=0, last=n_layers, context=2048)
   linked = link_stage_image(stage_ir, target="metal")  # or "vulkan" / "webgpu"
   ```
3. **Register launch/pull metadata** (if needed) via `register_workload()` in `ygaraty/serving/workload_registry.py`.
4. **Add missing kernels once** in `compiler/stage_ir/kernel_registry.py` (never per-model runners).

## Partitioning Arbitrary Inference Graphs

Any `ShapeTape` can be partitioned across heterogeneous devices using `partition_tape()` (`ygaraty/compiler/planners/partition.py`), which automatically inserts matched `p2p_send` / `p2p_recv` collectives across stage boundaries.
