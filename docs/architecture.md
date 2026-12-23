# Architecture: Compiler, Planner, Kernel Registry & Zero-Python Contributors

Ygaraty separates **orchestration** (Python coordinator, OpenAI API, chat UI, compiler, and distributed planner) from **execution** (zero-Python, zero-Deno standalone C contributors on Metal/Vulkan, plus browser WebGPU contributors).

```
  GGUF / Hugging Face (HF_HOME)  or  Tape / ShapeTape
                        │
                        ▼
        ┌───────────────────────────────┐
        │  1. Model Profiler & Planner  │  gguf_planner.py + cost.py + plan.py
        │  - per-layer trunk/MoE/KV/PLE │  - two-phase /join capability barrier
        │  - exact DP heterogeneous     │  - auto-splits (--splits auto)
        │    layer split & residency    │
        └───────────────┬───────────────┘
                        │  [first, last) + residency plan
                        ▼
        ┌───────────────────────────────┐
        │  2. Stage Image IR v2         │  stage_ir.py + packed_stage.py
        │  - direct GGUF tensor slices  │  - push constants & runtime patches
        │  - indirect & indexed MoE ops │  - in-stage sampling & MTP/DFlash
        └───────────────┬───────────────┘
                        │  symbolic kernel IDs
                        ▼
        ┌───────────────────────────────┐
        │  3. Unified Kernel Registry   │  kernel_registry.py + native_build.py
        │  - Metal (.metal / metallib)  │  - Vulkan (.comp / SPIR-V + spec consts)
        │  - WGSL (browser WebGPU)      │  - content-addressed cache (~/.cache/ygaraty/native)
        └───────┬───────────────┬───────┘
                │               │
                ▼               ▼
   ┌────────────────────┐  ┌────────────────────┐
   │ 4a. Native C       │  │ 4b. Browser WebGPU │
   │     Contributor    │  │     Contributor    │
   │  (zero Python,     │  │  (Chrome / Edge)   │
   │   zero Deno)       │  │                    │
   │  qwen4_worker.c    │  │  WGSL Stage Image  │
   │  agent.c + yg_*    │  │  relay / WebRTC    │
   └─────────┬──────────┘  └─────────┬──────────┘
             └───────────┬───────────┘
                         ▼
        ┌───────────────────────────────┐
        │  5. Python Coordinator        │  qwen4_session.py / http_api.py
        │  - /v1/chat/completions       │  - /v1/session & web chat UI
        │  - /qwen4/join & /exchange    │  - /qwen4/stage-image/<slot>
        └───────────────────────────────┘
```

## 1. Direct-GGUF Profiler & Heterogeneous Distributed Planner

Instead of requiring pre-packed bundles or manual `--splits`, Ygaraty reads tensor shapes, quantizations, and layer types directly from raw GGUF headers ([`ygaraty/compiler/gguf_planner.py`](../ygaraty/compiler/gguf_planner.py)):

- **`extract_gguf_profile(manifest)`** computes per-layer `trunk_bytes`, routed `moe_bytes`, `kv_per_slot_bytes` (Q8_0 K/V + QSA pools for attention layers; DeltaNet state + conv ring for recurrent layers), active bytes read per decode token (`trunk + moe * top_k / experts`), plus `embed_bytes`, `head_bytes`, and `ple_bytes`.
- **Two-phase capability handshake (`--splits auto`):** When multiple workers join a session, each worker reports its `capabilities` (`memory_budget_bytes`, `bandwidth_gb_s`, `backend`, `device_name`). The coordinator holds a short barrier until all slots register, runs **`plan_distributed_stages()`** (exact dynamic programming over contiguous layer intervals), and assigns each worker its optimal `[first, last)` range along with `pleResident`, `moeResidentLayers`, and `plannedSlots`.
- **Work cost model ([`ygaraty/compiler/cost.py`](../ygaraty/compiler/cost.py)):** Extends `task_work()` with `moe_matmul`, `moe_route`, `moe_combine`, `gated_delta`, and `qsa_attention` so compiler cost models cover both dense/training graphs and sparse MoE inference.

## 2. Stage Image IR v2

[`ygaraty/compiler/stage_ir.py`](../ygaraty/compiler/stage_ir.py) extends the compiler's format-1 resident dispatch image ([`packed_stage.py`](../ygaraty/compiler/packed_stage.py)) to **format 2** (100% backwards-compatible with format 1):

| Feature | Purpose |
| :--- | :--- |
| **`gguf` buffer slices** | Buffers reference `{shard, path, tensor, offset, length, quant}` so native C workers load weights directly from local GGUF / `HF_HOME` via `pread()`. |
| **Push constants (`push`, `pushPatches`)** | Per-dispatch scalar updates (`position`, `seq_len`, `layer_idx`, `slot_idx`, `expert_slot`) bound via Metal `setBytes` / Vulkan `vkCmdPushConstants` without rewriting the uniform pool. |
| **`dispatch_indirect` & `indexed_dispatch`** | GPU-driven sparse attention (`qsa_sparse_attn`) and top-K routed MoE (`moe_fgu_quant`, `moe_down_quant`) execute inside one command buffer with zero CPU round-trips. |
| **In-stage `sample` & `speculative`** | Terminal sampling (`qwen4_sampler.h`) and optional MTP / DFlash2 `draftProgram`/`verifyProgram` keep logits on the final worker so only 4-byte token IDs cross the network. |

The coordinator exposes any slot's compiled & linked Stage Image at `GET /qwen4/stage-image/<slot>?target=metal|vulkan|portable`.

## 3. Unified Kernel Registry & Cache

[`ygaraty/compiler/kernel_registry.py`](../ygaraty/compiler/kernel_registry.py) maps symbolic IR kernel IDs (`embed_hc_init`, `deltanet_step`, `qsa_select_pools`, `qsa_sparse_attn`, `moe_router_topk`, `moe_fgu_quant`, `moe_down_quant`, `moe_combine_hc`, `lm_head_gemv`, `mtp_draft_step`, `dflash_draft_step`) to concrete backend targets:

- **Metal (`target="metal"`):** Links to entry points in `qwen4_metal_stage.metal` (and `metal_kernels/*.metal`) with threadgroup sizes and content-addressed cache keys.
- **Vulkan (`target="vulkan"`):** Links to `SHADER_*` variants in `qwen4_vulkan_stage.comp` (and `qwen9b_spirv.json.gz`) with specialization constants (`D`, `H`, `K`, `SUBGROUP_SIZE`) and optional on-demand `glslc` SPIR-V compilation.
- **Native build cache ([`native_build.py`](../ygaraty/backends/native/native_build.py)):** Compiles and caches Metal `.dylib`, Vulkan `.so` + `.spv`, and the standalone C contributor binary under `~/.cache/ygaraty/native/`.

## 4. Zero-Python, Zero-Deno Native Contributors

The coordinator stays in Python (HTTP API, tokenizer, planner, chat UI), while native GPU contributors run as **standalone C binaries**:

- **`ygaraty-qwen4-worker` ([`qwen4_worker.c`](../ygaraty/backends/native/agent/qwen4_worker.c)):** Auto-built and used by default for Native Metal and Native Vulkan Qwen4 workers. Links only `libcurl`, `json-c`, `libcrypto`, and `libdl`; implements PLE n-gram `pread` + `IQ4_NL`/`Q8_0`/`BF16` decoding and rollback in C; supports SPKI TLS pinning (`--pin-spki`); and drives `libqwen4_metal_stage.dylib` / `libqwen4_vulkan_stage.so` directly with no Python or Deno runtime.
- **`ygaraty-agent` ([`agent.c`](../ygaraty/backends/native/agent/agent.c) + [`packed_stage.inc`](../ygaraty/backends/native/agent/packed_stage.inc)):** Executes compiled Stage Image IR v1 and v2 directly over the `yg_*` Metal/Vulkan command buffer ABI ([`stage_commands.h`](../ygaraty/backends/native/stage_commands.h): `YG_CMD_DISPATCH`, `YG_CMD_COPY`, `YG_CMD_FILL_ZERO`, `YG_CMD_DISPATCH_INDIRECT`, `YG_CMD_PUSH_4`).

## 5. Describing Inference Models with `ShapeTape`

Model recipes live under [`ygaraty/models/qwen/`](../ygaraty/models/qwen/README.md) (`qwen4_tape.py`, `qwen35_tape.py`) and lower through the model-agnostic compiler pass [`ygaraty/compiler/tape_inference.py`](../ygaraty/compiler/tape_inference.py) + buffer arena allocator [`ygaraty/compiler/arena.py`](../ygaraty/compiler/arena.py):

```python
from ygaraty.compiler.gguf_planner import WorkerProfile, extract_gguf_profile, plan_distributed_stages
from ygaraty.compiler.kernel_registry import link_stage_image
from ygaraty.compiler.tape_inference import lower_tape_to_stage_ir
from ygaraty.models.qwen import build_qwen4_tape

# 1. Profile raw GGUF headers and auto-split across heterogeneous GPUs
profile = extract_gguf_profile(manifest)
plan = plan_distributed_stages(profile, [amd_worker, m5_worker])

# 2. Describe each worker's layer slice purely as a unified ShapeTape
for st, target in zip(plan.stages, ("vulkan", "metal")):
    tape = build_qwen4_tape(manifest, st.first, st.last, mtp_drafts=1)
    stage_ir = lower_tape_to_stage_ir(tape, manifest, first=st.first, last=st.last)
    linked = link_stage_image(stage_ir, target=target)
```

## 6. How Everything Converges Going Forward

Right now `ygaraty-qwen4-worker` runs the hand-tuned Qwen4 Metal/Vulkan stages directly for maximum throughput (**44.9 tok/s** on M5, **14.8 tok/s** on AMD 680M), while `ShapeTape` → `tape_inference.py` → `stage_ir.py` → `kernel_registry.py` → `agent.c` provides the general compiled-IR path. Because both share the same GGUF planner, the same kernel library, the same `qwen4_sampler.h`, and the same C `libcurl` + `json-c` worker shell, new model families only need a `ShapeTape` recipe to run natively across Metal, Vulkan, and browser WebGPU without writing new C/ObjC host loops.

## 7. Distributed Training Stack (`training_second_season`)

The training stack mirrors the same separation between compiler/planner and native GPU execution:

- **Alpa-style hierarchical training planner (`ygaraty/compiler/training_planner.py`):** Converts `gguf_planner.ModelProfile` / `WorkerProfile` or `TrainingModelSpec` + `ClusterTopology` into a JSON plan (`emit_training_plan()`) combining Level-1 intra-op `(TP, DP, ZeRO-0/1/2)`, Level-2 exact-DP heterogeneous 1F1B pipeline stages, and Level-3 outer DiLoCo Hybrid Islands (blocking DO-12 and eager DO-13).
- **First-class Tape collectives (`tape.py`, `plan.py`, `cost.py`, `collectives.py`):** `all_reduce`, `copy_to_parallel_region`, `reduce_scatter`, `all_gather`, `p2p_send`, and `p2p_recv` differentiate automatically in `Tape.backward()` and execute over persistent TCP `YGT1` sockets (`P2PChannel`, `NetworkCollectiveGroup`).
- **Native Metal & Vulkan single-command-buffer training (`metal_training.{m,metal,py}`, `vulkan_training.{c,comp}`):** Shared `yg_train_*` C ABI running ConvNet and Causal Transformer forward/backward/optimizer rounds natively on Apple Metal (`MPSMatrixMultiplication` FP32/FP16-accum-FP32) and Linux Vulkan 1.2 (RADV). See [distributed-training.md](distributed-training.md) and [native-training.md](native-training.md).
