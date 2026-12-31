# Framework Architecture

Ygaraty is built around a strict separation between **model description**, **graph compilation & planning**, and **hardware execution**. Neither inference nor training has per-model servers, arenas, or runners.

```text
  User Workload (ModelSpec / JSON / TOML / ShapeTape)
                         │
                         ▼
         ┌───────────────────────────────┐
         │   Compiler & Graph IR         │
         │  • Tape / ShapeTape           │
         │  • Reverse-mode autodiff      │
         │  • Declarative DAG compiler   │
         │  • Block cost profiler & DP   │
         │  • Stage partitioner (P2P)    │
         └───────┬───────────────┬───────┘
                 │               │
        Inference│               │Training
                 ▼               ▼
    ┌────────────────────┐ ┌──────────────────────┐
    │ StageImageV2 +     │ │ Whole-tensor / Tiled │
    │ Arena Slot Planner │ │ StepPlan + Optimizer │
    │ (kernel_registry)  │ │ (AdamW / Muon / SGD) │
    └────────┬───────────┘ └──────────┬───────────┘
             │                        │
             ▼                        ▼
    ┌────────────────────────────────────────────┐
    │  Unified Native GPU ABI (gpu_runtime.h)    │
    │  Metal · Vulkan · ROCm/HIP  (+ WebGPU/CPU) │
    └────────────────────────────────────────────┘
```

## Core Layers

### 1. Graph IR (`ygaraty/compiler/graph/`)
- **`Tape`** (`tape.py`) — Rank-2 tensor DAG with concrete NumPy storage (`tape.values`), explicit reverse-mode autodiff (`tape.backward(loss)`), and first-class distributed collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `copy_to_parallel_region`, `p2p_send`, `p2p_recv`).
- **`ShapeTape`** (`shapes.py`) — Shape-only subclass of `Tape` with zero weight allocation in RAM, persistent mutable state declarations (`declare_state()` for KV caches, recurrent states, and optimizer moments), and public `op()` for declarative StageIR lowering.
- **Declarative Compiler** (`declarative.py`) — Lowers explicit layer-by-layer JSON/TOML or `ModelSpec` graphs (supporting `repeat`, `residual`, `parallel`, named wires `in`/`as`, weight tying `tie`, `stage_boundary`, and multi-loss lists) directly onto `ShapeTape` and whole-tensor `StepPlan`s.

### 2. Planners & Partitioners (`ygaraty/compiler/planners/` & `cost.py`)
- **Generic `ShapeTape` Block Profiler** (`cost.py`) — Computes per-block FLOPs, parameter bytes, activation bytes, and boundary tensor bytes directly from `tape.nodes` and `tape.shapes`, using `StageBoundary` / `Repeat` cut-points or automatic logical grouping.
- **Exact DP Stage Planner** (`plan_blocks_to_stages` in `cost.py`, `training_planner.py`, `gguf_planner.py`) — Partitions blocks across heterogeneous devices respecting VRAM budgets, compute speed (TFLOPS), and inter-stage link bandwidth.
- **Stage Partitioner** (`partition.py`) — Slices any `ShapeTape` into per-stage sub-tapes (`partition_tape` / `slice_shape_tape_stage`) and inserts matched `p2p_send` / `p2p_recv` collectives across stage boundaries.

### 3. Single-Source GPU Backends (`ygaraty/backends/native/` & `webgpu/`)
- **Unified Native GPU Runtime (`gpu_runtime.h`)** — One shared C ABI (`gpu_runtime_metal.m`, `gpu_runtime_vulkan.c`, `gpu_runtime_hip.hip`) powering both inference (`ygaraty-agent`) and training (`NativeTrainingExecutor`).
- **Single-Source Training Kernel Codegen (`kernel_codegen.py`)** — All 37 point/reduction/attention/norm/RoPE/optimizer ops and 8 conv/pool ops are defined once in Python and emitted for Apple Metal (`.metal`), Vulkan GLSL (`.comp`), and AMD ROCm/HIP (`.hip`), verified in CI by `tools/native/generate_training_kernels.py --check`.
- **StageIR & Kernel Registry (`compiler/stage_ir/`)** — Portable `StageImageV2` lowering with liveness-based memory arena aliasing and target linkers for Metal, Vulkan, and WebGPU (`WGSL`).

## Package Layer Boundaries

`ygaraty/compiler/` has **zero upward imports** from `training/`, `serving/`, `backends/`, or `models/` (enforced continuously by `tests/core/test_architecture_boundaries.py`). See `AGENTS.md` in the repository root for the full set of engineering rules ("The Ygaraty Way").
