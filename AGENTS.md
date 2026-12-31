# Engineering Guidelines — The Ygaraty Way

Ygaraty is a **general distributed computing framework for heterogeneous GPUs** (Apple Metal, Linux Vulkan, AMD ROCm/HIP, and browser WebGPU). **Inference and training are user-level workloads** built on one shared graph IR (`Tape` / `ShapeTape`), compiler, memory arena, planner, and runtime.

All new development — whether by human contributors or AI agents — **must** follow these rules:

## 1. Never Add Per-Model Servers, Runners, or Standalone Scripts
- **Do NOT** create new HTTP/TCP servers, bespoke per-model runners (`*_runner.py`, `*_server.py`, `*_worker.c`), per-model memory arenas, per-model stage builders, or one-off CLI subcommands.
- **Reuse the existing execution engines:**
  - **Inference:** lower `ShapeTape` → `StageImageV2` (`compiler/stage_ir/tape_inference.py` + `kernel_registry.py`) and execute on `ygaraty-agent` (Metal/Vulkan) or WebGPU.
  - **Training:** lower `ModelSpec` / declarative recipe → `ShapeTape` → whole-tensor `StepPlan` (`compiler/graph/declarative.py`) and execute via `NativeTrainingExecutor` (Metal/Vulkan/HIP) or CPU `runtime/local.py`.
  - **CLI:** run training through `ygaraty train --recipe <file> --distribution {local,diloco,pipeline}` (with orthogonal `ygaraty train plan` for dry-run planning and `ygaraty train serve` for inviting remote workers).
- Put exploratory experiments in `research/`, not as standalone scripts in `ygaraty/` or the repo root.

## 2. Express New Models Only as Recipes (`ModelSpec` / JSON / `ShapeTape`)
- **Training models:** author a declarative `.json` / `.toml` recipe or typed Python `ModelSpec` (`ygaraty/spec.py`) in `recipes/` declaring explicit `inputs`, `layers`, `loss`, and `optimizer`. Never add a hardcoded `"kind"` preset or per-model `Recipe` class.
- **Inference models:** author a single `ShapeTape` recipe (`ygaraty/models/<name>_tape.py`) using `declare_state()` and `op()`. Register launch/pull metadata in `ygaraty/serving/workload_registry.py` instead of branching on model names in `cli.py`, `launch.py`, or `tape_inference.py`.

## 3. Add Missing Operations as Reusable Primitives (Single Source of Truth)
When a new workload requires an operation that does not exist yet, add it **once** through the standard pipeline rather than writing a bespoke workaround:
1. **Graph & autodiff:** `ygaraty/compiler/graph/tape.py`
2. **CPU reference kernel:** `ygaraty/runtime/kernels.py`
3. **Native GPU training kernels (Metal + Vulkan + ROCm/HIP):** add one entry to `ygaraty/backends/native/training/kernel_codegen.py` and regenerate shaders via `python -m ygaraty.backends.native.training.kernel_codegen`. Never hand-edit generated `.metal` / `.comp` / `.hip` files.
4. **Declarative compiler & typed DSL:** expose in `ygaraty/compiler/graph/declarative.py` and `ygaraty/spec.py`.
5. **Inference StageIR kernels:** register in `ygaraty/compiler/stage_ir/kernel_registry.py`.

## 4. Respect Package & Runtime Boundaries
- **`compiler/` has zero upward imports:** `ygaraty/compiler/` must never import from `training/`, `serving/`, `backends/`, or `models/` (enforced by `tests/core/test_architecture_boundaries.py`).
- **Unified native GPU ABI:** native Metal, Vulkan, and HIP code must build on `ygaraty/backends/native/gpu_runtime.h` rather than duplicating device/buffer/queue glue.
- **Keep planning generic:** use `StageBoundary`, `profile_shape_tape_blocks()`, `plan_blocks_to_stages()`, and `slice_shape_tape_stage()` rather than assuming a uniform Transformer layer stack.

## 5. Required Verification Before Pushing
```sh
pytest tests/core/ tests/test_public_api.py -q
python tools/native/generate_training_kernels.py --check
```
