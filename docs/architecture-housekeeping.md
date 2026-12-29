# Architecture Housekeeping Plan

This document tracks the structural cleanup, decoupling, and compiler/planner convergence work across Ygaraty's inference, training, compiler, and native backend stacks.

It is grounded in an audit of `main` at `f7d638dd` (~135k LOC across `ygaraty/`). Like [polishment-plan.md](polishment-plan.md), each phase is broken into self-contained, testable steps so we can land improvements incrementally without breaking working inference or training flows.

---

## 1. Current State: Compatibility Matrix

### Inference

| Model / Path | `ShapeTape` | `tape_inference.py` | `StageImageV2` | `kernel_registry.py` | `gguf_planner.py` / `ExecutionDAG` | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.5 / S5-nano** (native) | Yes | Yes | Yes | Yes | Split SSH only (`qwen3.8-27b`) | Runs on `ygaraty-agent`. Legacy F32/BF16 0.8B still routes to `metal_image.py`; older 9B to Format-1 `packed_stage.py`. |
| **Qwen3-MoE** (native) | Yes | Yes | Yes | Yes | Split SSH only | Runs on `ygaraty-agent`. |
| **Kolibri / Bienenelfe** (native) | Yes | Yes | Yes | Yes | No (uniform split) | Runs on `ygaraty-agent`. |
| **Inkling-2-Mini** (native) | No | No | Yes (direct) | Yes | Hardcoded `[0,18,24]` in `split_run.py` | `models/inkling2_tape.py` never imports `Tape`/`ShapeTape`; builds `StageImageV2Builder` directly. |
| **Muse-Glimmer-1.5-30B NVFP4 + DFlash-2** | No | No | Yes (direct); DFlash-2: No | Yes | No (hardcoded `[0,52]`, 1 worker) | `models/muse_glimmer_tape.py` skips `Tape`; `models/muse_glimmer_runner.py` & `muse_dflash2.py` drive `ctypes` directly and bypass `ygaraty-agent`. |
| **Pascal-Mini-Base** (`aspas_rlm_v11`) | No | No | No | No | No (1 worker) | `models/pascal_runner.py` drives `packed_metal.m` via `ctypes`; `backends/native/pascal_launch.py` reuses `muse_launch.py`'s `ThreadingHTTPServer`. |
| **Qwen4-35B-A3B** (native) | Unused | Unused | Debug route only | Unused | Opt-in `--splits auto` | Production runs bespoke `ygaraty-qwen4-worker` + `libqwen4_{metal,vulkan}_stage`. Even the debug route calls `stage_ir.compile_qwen4_stage_ir()`, bypassing `qwen4_tape.py`. |
| **Browser / Deno WebGPU** | Yes (except Inkling-2) | No | No | No | No | Separate JSON v3 compiler in `backends/webgpu/distribution.py` + per-family `.mts` runners. |
| **Vision / Multimodal** | Yes (`qwen_vision_tape.py`) | No (custom lowerer) | Yes | Yes | `plan_execution_dag()` has 0 prod callers | Local macOS uses `ctypes` (`multimodal/metal_vision.py`). `agent.c` has `run_vision_step`, but `RemoteVisionClient` has 0 prod callers. |
| **`ygaraty/inference/`** | Yes (F64 CPU) | No | No | No | No | Small rank-2 F64 CPU evaluator for `Tape.forward()` and training artifacts; unrelated to LLM serving. |

### Training

| Training Path | `Tape` / `ShapeTape` | `plan.py` & `optimizer.py`/`muon.py` | `training_planner.py` | Tape Collectives | Execution Backend |
| --- | --- | --- | --- | --- | --- |
| `ygaraty train` default (`transformer.py`, `mlp.py`) | Yes | Yes | No | No | CPU NumPy `runtime/local.py` |
| `ygaraty train serve` / `contribute` / `lan` (`convnet_webgpu.py`, `session.py`, `lan.py`) | Yes | Yes | No | No | WebGPU `resident_training.mts`, Deno `peer_training.mts`, or native `MetalTrainingExecutor` |
| `ygaraty train diloco` (`lan_diloco_transformer.py`) | No | No (hand-emits `Task`s for fwd/bwd/clip/AdamW/Muon) | No | No (raw TCP chunked YGT1) | Native Metal/Vulkan/HIP C ABI |
| `ygaraty train pipeline` (`lan_1f1b_transformer.py`) | No | No (hand-emits `Task`s; host NumPy Adam) | No (manual `--layer-split`) | No (`P2PChannel` direct) | Native Metal/Vulkan/HIP C ABI |
| `alpa_transformer.py` | No | No (hand-emits `Task`s) | Cosmetic (logged & discarded) | No (in-memory YGT1) | Native Metal/Vulkan/HIP C ABI |
| `ygaraty train plan` (`native_cli.py`) | N/A | N/A | Yes (dry-run JSON) | N/A | None |
| `convnet.py`, `convnet_growth.py`, `torch_mlp.py` | No | No | No | No | PyTorch eager |

---

## 2. Core Structural Problems to Fix

1. **Four disconnected worlds inside `ygaraty/compiler/`:** Classic rank-2 autodiff (`tape.py`/`plan.py`), Format-2 Stage Image IR (`tape_inference.py`/`stage_ir.py`/`kernel_registry.py`), Legacy Format-1 & template shader generators (`packed_stage.*`/`packed_matvec.py`/`delta_projections.py`), and standalone analytical planners (`gguf_planner.py`/`training_planner.py`).
2. **Explicit layering violations:**
   - `compiler → models`: `tape_inference.py` imports `build_qwen4_tape`; `model_audit.py` imports `qwen35_tape`.
   - `compiler → backends`: `tape_inference.py` imports `backends.native.tape_stage.add_admission`; `kernel_registry.py` hardcodes paths into `backends/native/qwen4_*`; `packed_stage.mjs` imports from `backends/webgpu/browser/`.
   - `models → backends`: `qwen35_tape.py` imports `backends/webgpu/distribution.py`; 7 model files import checkpoint readers from `backends/webgpu/checkpoints/`; native GPU/HTTP engines (`muse_glimmer_runner.py`, `muse_dflash2.py`, `pascal_runner.py`) live inside `models/`.
3. **Inverted control-plane ownership:** `ygaraty/backends/webgpu/` (~73k LOC) owns the backend-neutral CLI, launcher, daemon, SSH fleet & split orchestrator, model registry, GGUF/safetensors loaders, terminal chat, and live coordinator — including live production code under `backends/webgpu/_legacy/` (`qwen_protocol.py`, 2,420 LOC).
4. **Duplicated servers, builders, trainers, transports, and optimizers:**
   - **4 OpenAI/Chat HTTP servers** (`webgpu/server.py`, `native/qwen4_session.py`, `native/muse_launch.py` reused by `pascal_launch.py`, and `models/muse_glimmer_runner.py`) despite `ygaraty/backend_contracts` already defining the host/session contract.
   - **3 native C/Metal/Vulkan JIT build helpers** (`native_build.py`, `metal_vision.py`, `muse_glimmer_runner.py`).
   - **4 incompatible Transformer trainers** (`transformer.py`, `alpa_transformer.py`, `lan_diloco_transformer.py`, `lan_1f1b_transformer.py`).
   - **5 training networking stacks** (HTTP DiLoCo, Deno HTTP tree, big-endian `!I` chunked TCP YGT1, little-endian `<I` persistent TCP `P2PChannel`, and test-only `NetworkCollectiveGroup`).
   - **6+ optimizer implementations** (`compiler/optimizer.py`, `compiler/muon.py`, `lan_diloco_transformer.py:_emit_optimizer_tasks`, `alpa_transformer.py`, `lan_1f1b_transformer.py` host NumPy Adam, `collectives.py:ZeRO1Adam`).

---

## 3. Housekeeping Phases

### Phase 1 · High-Leverage Quick Fixes & Layering Hygiene

Low-risk, high-signal cleanups that fix immediate bugs, misleading names, and upward imports.

- [x] **H1.1 · Expose `"hip"` in training CLI & rename multi-backend executor**
  - Add `"hip"` to `--backend` choices in `ygaraty/training/native_cli.py` and `ygaraty/training/native_client.py`.
  - Rename `MetalTrainingExecutor` → `NativeTrainingExecutor` (keep `MetalTrainingExecutor` alias for backwards compatibility) and extract C ABI build/load helpers.
  - Clean up `_KeepAliveClient` in `ygaraty/training/native_client.py` (remove dead `_connect()` or make its per-request close behavior explicit).
- [x] **H1.2 · Fold `split_run.py:resident_profile()` into `gguf_planner.extract_gguf_profile()`**
  - Add `all_experts_resident: bool = False` and Inkling-2 KV/head accounting directly in `ygaraty/compiler/gguf_planner.py` so `split_run.py` stops monkey-patching `ModelProfile`.
- [x] **H1.3 · Centralize native Metal/Vulkan JIT compilation in `native_build.py`**
  - Replace duplicate `clang`/`c++` build helpers in `ygaraty/multimodal/metal_vision.py` and `ygaraty/models/muse_glimmer_runner.py` (and `pascal_runner.py` if applicable) with shared entrypoints in `ygaraty/backends/native/native_build.py`.
- [x] **H1.4 · Remove upward compiler & model imports**
  - Move `add_admission()` from `ygaraty/backends/native/tape_stage.py` into `ygaraty/compiler/stage_ir.py`.
  - Remove `build_qwen4_tape` import/re-export from `ygaraty/compiler/tape_inference.py`.
  - Move `ygaraty/compiler/model_audit.py` to `ygaraty/bench/model_audit.py`.
  - Move native runtime/HTTP engines (`muse_glimmer_runner.py`, `muse_dflash2.py`, `pascal_runner.py`) out of `ygaraty/models/` into `ygaraty/backends/native/` (keep thin compatibility re-exports if needed by external scripts).

### Phase 2 · Extract Backend-Neutral Control Plane & Unify HTTP Serving

Invert the dependency arrow so `backends/webgpu/` and `backends/native/` are leaf backends under a shared control plane.

- [x] **H2.1 · Extract `ygaraty/checkpoints/` from `ygaraty/backends/webgpu/checkpoints/`**
  - Move GGUF/safetensors readers, family metadata, chat templates, and tokenizer adapters into a backend-neutral `ygaraty/checkpoints/` package.
  - Keep compatibility shims in `ygaraty/backends/webgpu/checkpoints/` during transition, then migrate all imports in `models/`, `multimodal/`, and `backends/native/`.
- [x] **H2.2 · Extract `ygaraty/serving/` from `ygaraty/backends/webgpu/`**
  - Move backend-neutral CLI, launcher, daemon, managed sessions, SSH fleet (`remotes.py`, `split_run.py`, `remote_peer.py`), terminal chat, history, profiles, model registry (`model_registry.py`, `models.toml`), and coordinator (`server.py`, `http_api.py`).
  - Promote live modules out of `backends/webgpu/_legacy/` (`qwen_protocol.py`, `conversations.py`, `chat_slots.py`, `transport.py`, `prepared.py`, `join_capabilities.py`) into `ygaraty/serving/` and retire the misleading `_legacy/` name.
  - Keep `ygaraty/backends/webgpu/` focused strictly on browser WebGPU assets, `distribution.py`, and WebGPU backend adapters.
- [x] **H2.3 · Unify the 4 OpenAI/Chat HTTP servers via `backend_contracts`**
  - Define a single shared HTTP host (`ygaraty/serving/native_http.py` alongside `ygaraty/serving/server.py` + `http_api.py`) backed by `ygaraty/backend_contracts`.
  - Implement thin session adapters for `StandardSession`, `Qwen4Session`, `MuseSession`, and `PascalSession`.
  - Delete duplicated `ThreadingHTTPServer` / CORS / Bearer auth / SSE / `/chat` asset handlers in `qwen4_session.py`, `muse_launch.py`, `pascal_launch.py`, and `muse_glimmer_runner.py`.
- [x] **H2.4 · Organize `ygaraty/backends/native/` into subpackages**
  - `backends/native/agent/` — C contributor binaries & device drivers (`agent.c`, `packed_metal.m`, `vulkan_device.cpp`).
  - `backends/native/training/` — `executor.py`, `metal_training.*`, `vulkan_training.*`, `hip_training.hip`.
  - `backends/native/engines/` — specialized in-process native engines (`muse_*`, `pascal_*`).
  - `backends/native/legacy/` — quarantine hardcoded 0.8B F32/BF16 prototypes (`qwen_model.*`, `attention_layer.*`, `delta_layer.*`, `array_stage.py`, `opencl_stage.py`, `contributor_worker.py`, `metal_image.py`, `client.py`) for deprecation.

### Phase 3 · Split `compiler/` & Unify Training Stack

Make `ygaraty/compiler/` modular and eliminate the split between `Tape`/`Compiler` and native GPU training.

- [ ] **H3.1 · Split `ygaraty/compiler/` into focused subpackages**
  - `compiler/graph/` — `tape.py`, `shapes.py`, `parameters.py`, `plan.py`, `sequence*.py`, `optimizer.py`, `muon.py`, `tasks.py`, `spec.py`, `export.py`, `cost.py`, `layouts.py`, `convolution.py`.
  - `compiler/stage_ir/` — `stage_ir.py`, `tape_inference.py`, `arena.py`, `kernel_registry.py`, `metal_kernels/`, `vulkan_kernels/`.
  - `compiler/planners/` — `gguf_planner.py`, `training_planner.py`.
  - `compiler/legacy_packed/` — Format-1 `packed_stage.*`, `packed_metal.py`, `vulkan_library.py`, `packed_matvec.py`, `delta_projections.py`, `gated_mlp.py`, `vocab_head.py`, `qwen9b_*`.
  - Preserve public re-exports in `ygaraty/compiler/__init__.py`.
- [ ] **H3.2 · Unify training optimizer emission**
  - Extend `compiler/optimizer.py` and `compiler/muon.py` to support whole-tensor (non-tiled) mode, AdamW `weight_decay`, `lr_scale`, and global L2 gradient clipping.
  - Delete duplicated optimizer lowering in `lan_diloco_transformer.py:_emit_optimizer_tasks` and `alpa_transformer.py`, and replace host NumPy Adam in `lan_1f1b_transformer.py` where GPU-resident state is available.
- [ ] **H3.3 · Unify native Transformer training & TCP/YGT1 transport**
  - Add fused `mha_causal_fwd` / `mha_cross_fwd` primitives (with `backward()`) to `ShapeTape`, or extract one shared stage-aware compiled Transformer builder used by `alpa_transformer.py`, `lan_diloco_transformer.py`, and `lan_1f1b_transformer.py`.
  - Split `lan_diloco_transformer.py` (1,362 LOC) into model builder, checkpointing/LR utilities, and coordinator/worker runner.
  - Unify TCP/YGT1 wire framing (`!I` chunked in `lan_diloco_transformer.py` vs `<I` in `collectives.py:P2PChannel`) into a single transport module in `ygaraty/training/tensor_transport.py`.
- [ ] **H3.4 · Wire `training_planner.py` into `lan_1f1b_transformer.py` & `alpa_transformer.py`**
  - Accept a `PipelineStagePlan` / `HybridIslandPlan` from `training_planner.py` directly in `lan_1f1b_transformer.py` (keeping `--layer-split` as an explicit override).
  - Remove the dead/cosmetic `plan_hybrid_islands()` call in `alpa_transformer.py` or actually drive stage/island configuration from it.
- [ ] **H3.5 · Quarantine research-only runtime & training modules**
  - Move `runtime/{budget,capture,scheduler}.py` (only imported by `research/`) and unreferenced training experiments (`convnet_growth.py`, `growth_policy.py`, `factorization.py`) out of the hot production package or mark them explicitly under `legacy`/`research`.

### Phase 4 · Explicit Convergence Decisions (Inference IR & Unwired Features)

Before writing more code on top of half-wired abstractions, settle four binary design decisions:

- [ ] **D1 · Qwen4 convergence:** Either migrate `qwen4_session.py` onto `StageImageV2` + `ygaraty-agent` (retiring `qwen4_worker.c`, `qwen4_native_host.py`, and `stage_ir.compile_qwen4_stage_ir`), **or** formally keep the bespoke Qwen4 native stage and delete the dead `qwen4_tape.py` / `compile_qwen4_stage_ir` code to stop silent drift.
- [ ] **D2 · `*_tape.py` contract:** Rename `models/inkling2_tape.py` and `models/muse_glimmer_tape.py` to `*_stage.py` if they intentionally emit `StageImageV2` directly, **or** lower them through `ShapeTape` + `tape_inference.py` if Tape-level passes (like real `arena.py` aliasing) are required for all models.
- [ ] **D3 · `arena.py` & `tape_inference.py` generality:** Either wire `arena.allocate_arena()` into actual `StageImageV2Builder` scratch buffer aliasing (removing hardcoded scratch buffers in `tape_inference.py`), **or** rename it to `estimate_scratch_arena()` so its metadata-only nature is honest. Extract model-specific prefill rewrites (`qwen35_prefill.py` and `cfg.get("family")` branches in `tape_inference.py`) into family-registered passes.
- [ ] **D4 · Unwired distributed IR features:**
  - `gguf_planner.plan_execution_dag()` + `multimodal/remote_vision.py:RemoteVisionClient` — wire into `serving/` coordinator or mark experimental in `docs/heterogeneous-dag.md`.
  - `launch.py` multi-worker splitting — route through `gguf_planner.plan_distributed_stages()` consistently instead of naive `i * layers // N`.
  - Tape collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `p2p_send`, `p2p_recv`) — implement runtime dispatch backed by `training/collectives.py` or document them as planner-only IR.

---

## 4. Verification Gates for Every Housekeeping PR

Every PR on `chore/architecture-housekeeping` (or stacked sub-branches) should keep these gates green:

1. **Lint & formatting:** `ruff check .` and `ruff format --check .`
2. **Offline compiler & contract suites:**
   - `python -m unittest discover -s tests/contracts -v`
   - Offline compiler suite listed in `ygaraty/compiler/README.md`
   - `tests/compiler/test_muse_glimmer_nvfp4.py` and `tests/compiler/test_pascal_rlm.py`
3. **Training & webgpu offline suites:**
   - `python -m unittest discover -s tests -p "test_training*.py"`
   - `tests/test_metal_training.py`, `tests/test_distributed_parallelism.py`, `tests/test_heterogeneous_dag.py`
4. **Package boundary checks:** `test_package_layout` (extend it to assert zero `compiler → models/backends` and zero `models → backends` imports once Phase 1–2 land).
