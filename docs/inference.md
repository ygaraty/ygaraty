# Distributed Inference

From the perspective of the Ygaraty framework, **inference is simply a forward-only, stateful `ShapeTape` workload**. Rather than shipping per-model C++ engines or custom HTTP servers, Ygaraty compiles any model's `ShapeTape` (weights + persistent `declare_state()` KV/recurrent caches) into a portable **`StageImageV2`** program with liveness-based memory arena aliasing, partitions it across heterogeneous GPUs, and executes it on the shared `ygaraty-agent` runtime.

```{mermaid}
flowchart LR
    T["Model ShapeTape (*_tape.py)"] --> L["lower_tape_to_stage_ir (Op Registry + Arena Slot Aliasing)"]
    L --> P["partition_tape (Exact-DP VRAM/BW Split + P2P)"]
    P --> K["link_stage_image (Metal / Vulkan / WebGPU WGSL)"]
    K --> A["ygaraty-agent (gpu_runtime.h)"]
    A --> UI["OpenAI /v1 API & Built-in Chat UI"]
```

## How Inference Maps onto Framework Primitives

1. **Zero-storage graph (`ShapeTape`):** A model file (`ygaraty/models/<model>_tape.py`) declares weight shapes, persistent mutable state buffers (`declare_state()` for KV caches or recurrent states), and forward ops (`tape.op(...)`) without allocating weights in host RAM.
2. **Arena slot allocation (`lower_tape_to_stage_ir`):** The compiler computes tensor liveness across the forward graph and aliases non-overlapping intermediate activations into a minimal set of reusable GPU arena slots.
3. **Heterogeneous stage partitioning (`gguf_planner.py` + `partition.py`):** Given a pool of machines (e.g., an Apple Silicon laptop + an AMD Vulkan Linux desktop), exact dynamic programming splits layers proportionally to each device's VRAM and memory bandwidth, inserting matched `p2p_send` / `p2p_recv` transfers at stage boundaries.
4. **Target linking (`kernel_registry.py`):** Each stage's `StageImageV2` is linked to native Metal (`.metal`), Vulkan SPIR-V (`.comp`), or browser WebGPU (`WGSL`) kernels from one shared registry.
5. **Unified serving layer (`ygaraty/serving/`):** All models share one OpenAI-compatible `/v1` HTTP API and built-in web/terminal chat UI.

![Built-in web chat UI served by the shared inference runtime](assets/web-chat.png)

## Running Inference via CLI

### Single Machine

```sh
# Pull and run a model with built-in web chat + OpenAI-compatible /v1 API
ygaraty run qwen3.5-0.8b --open-chat

# Run a quantized GGUF model directly from Hugging Face
ygaraty run unsloth/Qwen3.5-9B-GGUF:Q4_K_M --open-chat
```

### Split Across Heterogeneous GPUs (LAN or SSH)

```sh
# Pool two heterogeneous laptops over LAN with automatic exact-DP stage splitting
ygaraty launch unsloth/Qwen3.5-9B-GGUF:Q4_K_M \
  --workers 2 --splits auto --lan --show-invite --open-chat

# On each worker machine:
ygaraty join --runtime native --slot 0
```

Or split directly across SSH remotes:

```sh
ygaraty run qwen3.8-27b --remote machine-a --remote machine-b --open-chat
```

See [Daily Use & Chat UI](daily-use.md) (for terminal & web chat screenshots and session management), [OpenAI-Compatible API](api.md), and [SSH Remotes](ssh.md).

## Adding a New Inference Model

Adding a new inference model requires **only a `ShapeTape` file** — never a custom server, arena, or C runner. See [Extending Ygaraty](extending.md) for the exact checklist.
