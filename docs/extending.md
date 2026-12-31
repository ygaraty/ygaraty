# Extending Ygaraty

Ygaraty is designed so that adding a new model, layer, loss, or GPU kernel **never** requires writing a new HTTP server, bespoke C runner, memory arena, or standalone script. Every extension plugs into one shared graph IR (`Tape` / `ShapeTape`) and single-source codegen pipeline.

```{mermaid}
flowchart LR
    OP["1. Graph & Autodiff (compiler/graph/tape.py)"] --> CPU["2. CPU Reference (runtime/kernels.py)"]
    CPU --> CG["3. Single-Source GPU Codegen (kernel_codegen.py)"]
    CG --> SH["4. Regenerate Metal / Vulkan / HIP Shaders"]
    SH --> DSL["5. Expose in Declarative Compiler & ygaraty.spec"]
    DSL --> TST["6. Finite-Diff + CPU/GPU Parity Tests"]
```

## Using Your Favorite AI Coding Harness

The repository ships a root **`AGENTS.md`** file that encodes **"The Ygaraty Way"** (architecture boundaries, single-source kernel codegen rules, no per-model servers/runners, and required verification commands).

Modern AI coding harnesses — **Antigravity**, **Claude Code**, **Codex**, **Cursor**, and others — read `AGENTS.md` automatically at session start. You can ask your harness to extend Ygaraty directly, and it will follow the exact framework contracts.

### Example Prompts for Your Harness

- **Add a new training model:**
  > *"Add a new declarative recipe in `recipes/my_model.json` and a 1-to-1 Python `ModelSpec` in `recipes/my_model.py` using `RMSNorm`, `RoPE`, `CausalMHA`, and `SwiGLU`. Verify it compiles to `ShapeTape`, lowers to a native `StepPlan`, and runs with `ygaraty train --recipe recipes/my_model.json --distribution local`."*
- **Add a new differentiable layer / op (e.g., `gelu` or `group_norm`):**
  > *"Follow `AGENTS.md` to add differentiable `gelu` (`gelu` + `gelu_backward`) to `Tape`, CPU `runtime/kernels.py`, single-source `kernel_codegen.py`, `declarative.py`, and `ygaraty/spec.py`. Regenerate Metal/Vulkan/HIP shaders, add finite-difference + CPU/GPU parity tests, and run `generate_training_kernels.py --check`."*
- **Add a new inference model:**
  > *"Add a pure `ShapeTape` inference recipe in `ygaraty/models/my_model_tape.py` using `declare_state()` and `op()`, register its launch metadata in `ygaraty/serving/workload_registry.py`, and verify `lower_tape_to_stage_ir()` + `tests/core/test_architecture_boundaries.py`."*

---

## Extension Checklists

### 1. Adding a New Training Model
1. Author a `.json` / `.toml` recipe or Python `ModelSpec` (`ygaraty/spec.py`) in `recipes/`.
2. Declare explicit `inputs`, `layers` (`repeat`, `residual`, `parallel`, named wires `in`/`as`, weight tying `tie`, `stage_boundary`), `loss`, and `optimizer`.
3. Run it directly with:
   ```sh
   ygaraty train --recipe recipes/my_model.json --distribution local
   ygaraty train plan --recipe recipes/my_model.json --devices-per-island 2
   ```
4. **Never** create a new per-model `Recipe` class or hardcoded `"kind"` preset.

### 2. Adding a New Differentiable Op / Layer
1. **Graph & reverse-mode autodiff:** add the forward method and backward rule in `ygaraty/compiler/graph/tape.py`.
2. **CPU reference kernel:** implement forward and backward in `ygaraty/runtime/kernels.py`.
3. **Single-source GPU kernels (Metal, Vulkan, ROCm/HIP):** add the op spec and shared kernel body in `ygaraty/backends/native/training/kernel_codegen.py`, wire any extra attributes in `ygaraty/backends/native/training/executor.py`, and regenerate all three backends:
   ```sh
   python -m ygaraty.backends.native.training.kernel_codegen
   python tools/native/generate_training_kernels.py --check
   ```
   *(Never hand-edit generated `.metal`, `.comp`, or `.hip` files.)*
4. **Declarative compiler & Python DSL:** expose the op in `ygaraty/compiler/graph/declarative.py` and `ygaraty/spec.py`.
5. **Tests:** add finite-difference gradient checks and CPU vs. native GPU parity tests in `tests/core/`.

### 3. Adding a New Inference Model or StageIR Kernel
1. Author `ygaraty/models/<name>_tape.py` using `ShapeTape` (`declare_state()` + `op()`).
2. If a new GPU kernel is required, register it once in `ygaraty/compiler/stage_ir/kernel_registry.py` (for `metal`, `vulkan`, and/or `webgpu`) and `op_registry.py`.
3. Register pull/launch metadata in `ygaraty/serving/workload_registry.py` if needed.

---

## Architecture Guardrails & Verification

Before opening a pull request, always run:

```sh
pytest tests/core/ tests/test_public_api.py -q
python tools/native/generate_training_kernels.py --check
```

`tests/core/test_architecture_boundaries.py` automatically enforces that:
- `ygaraty/compiler/` has **zero upward imports** from `training/`, `serving/`, `backends/`, or `models/`.
- `ygaraty/models/*_tape.py` files remain pure `ShapeTape` graphs with no backend or HTTP server coupling.
- `ygaraty/compiler/stage_ir/tape_inference.py` stays free of model-family branches.
