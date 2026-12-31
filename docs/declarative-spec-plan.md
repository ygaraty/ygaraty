# Declarative Model Spec & Generic `ShapeTape` Execution Plan

> **Branch:** `feat/file-based-training-recipes`
> **Goal:** Make Ygaraty's model-authoring and execution stack genuinely model-agnostic from top to bottom — one typed Python DSL (`ygaraty.spec`), one 1-to-1 JSON/TOML declarative schema, one `ShapeTape` graph compiler, and one native GPU `StepPlan` lowering path for Metal, Vulkan, ROCm/HIP, WebGPU, and CPU.

---

## Core Design Principles

1. **No per-model runners or implicit presets.** A model is defined by its explicit `inputs`, `layers`, `loss`, and `optimizer` — whether written in Python (`ygaraty.spec`) or JSON/TOML.
2. **One compiler, two frontends.** `ygaraty.spec` objects serialize 1-to-1 to the declarative JSON/TOML schema and lower through the exact same `build_shape_tape_from_spec()` compiler onto `ShapeTape`.
3. **Inference and training share the same graph.** Omitting `loss` (or compiling with `backward=False`) yields an inference-only `ShapeTape`; adding `loss` + `backward=True` yields the full forward + reverse-mode gradient graph.
4. **Native GPU parity.** Any differentiable `ShapeTape` built from supported ops lowers directly to a whole-tensor `Task` DAG + optimizer (`StepPlan`) for `NativeTrainingExecutor` (Metal, Vulkan, ROCm/HIP) — no `TransformerTierSpec` detour.

---

## Baseline Already Completed (Phase 0)

- [x] **Phase 0a:** File-based `--recipe FILE` support across `ygaraty train`, `diloco`, `pipeline`, `plan`, and `serve` (`ygaraty/training/recipe_loader.py`).
- [x] **Phase 0b:** Declarative `ShapeTape` compiler (`ygaraty/compiler/graph/declarative.py`) supporting `inputs`, `layers` (`embedding`, `linear`, `layer_norm`, `mha_causal`, `conv2d`, `maxpool2d`, `avgpool2d`, `relu`, `sigmoid`, `tanh`, `softmax`, `dropout`, `scale`, `residual`, `repeat`), explicit `loss` (`cross_entropy`, `mse`, `sum`), and `optimizer`.
- [x] **Phase 0c:** Rewrote bundled recipes (`recipes/causal_lm_tiny.json`, `recipes/causal_lm_100m.json`, `recipes/convnet_fashion_mnist.json`) with explicit layer-by-layer definitions and explicit loss functions.

---

## Phase 1 · Typed Python Spec DSL (`ygaraty.spec`)

**Objective:** Give user scripts clean, typed, immutable building blocks that compile directly to `ShapeTape` and round-trip losslessly to/from JSON and TOML.

### Deliverables
- New module `ygaraty/spec.py` (re-exported from `ygaraty/__init__.py` as `ygaraty.spec` or top-level symbols):
  - **Inputs:** `Input(shape, dtype="float32")`
  - **Layers:** `Embedding(vocab, dim, input="tokens", name=None, padding_idx=None)`, `Linear(out, bias=True, name=None)`, `LayerNorm(eps=1e-5, name=None)`, `CausalMHA(heads, dropout=0.0, seq_len=None, name=None)`, `Conv2d(out_channels, in_channels=None, height=None, width=None, name=None)`, `MaxPool2d(name=None)`, `AvgPool2d(name=None)`, `Activation(kind)` (`"relu"`, `"sigmoid"`, `"tanh"`, `"softmax"`), `Dropout(prob, tag=None, seed=1)`, `Scale(factor)`
  - **Combinators:** `Residual(layers)`, `Repeat(count, layers, prefix="l")`
  - **Losses:** `CrossEntropy(targets="targets", label_smoothing=0.0, ignore_index=None)`, `MSE(targets="targets")`, `Sum()`
  - **Optimizers:** `AdamW(lr=1e-3, weight_decay=0.0, clip_norm=0.0, ...)`, `Muon(lr=1e-3, muon_lr_mult=20.0, muon_momentum=0.95, muon_ns_steps=5, ...)`, `SGD(lr=1e-2, clip_norm=0.0)`
  - **Top-level:** `ModelSpec(name, inputs, layers, loss=None, optimizer=None, ...)` with:
    - `.to_dict()` / `ModelSpec.from_dict(data)`
    - `.save(path)` / `ModelSpec.load(path)` (`.json` and `.toml`)
    - `.compile(backward=False, ...)` → `CompiledDeclarativeTape`
- Update `ygaraty/training/recipe_loader.py` so a `.py` recipe returning a `ModelSpec` (or `MODEL` / `build_model()`) works identically to JSON/TOML.
- Update `recipes/custom_mlp_tape.py` (or add `recipes/custom_mlp_spec.py`) to showcase `ModelSpec`.
- Unit tests in `tests/core/test_spec_dsl.py` verifying Python → JSON → `ModelSpec.from_dict()` round-trip, `ShapeTape` compilation, and validation errors.

### Acceptance Criteria
- Every bundled JSON recipe loads via `ModelSpec.load(...)` and round-trips to an identical `ShapeTape` (same parameters, shapes, and node count).
- `pytest tests/core/ tests/test_public_api.py` passes cleanly.

---

## Phase 2 · Generic `ShapeTape` → Native `StepPlan` Lowering

**Objective:** Execute **any** differentiable `ShapeTape` (not just the hardcoded Transformer) on `NativeTrainingExecutor` (Metal, Vulkan, ROCm/HIP) and CPU.

### Deliverables
- Add `lower_shape_tape_to_step_plan(compiled: CompiledDeclarativeTape, *, seed=2026) -> tuple[StepPlan, dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]` in `ygaraty/compiler/graph/declarative.py` (or a dedicated `ygaraty/compiler/graph/native_lowering.py`):
  - Runs `tape.backward(loss)` on `ShapeTape` if not already differentiated.
  - Translates every forward + backward `Tape` `Node` directly into whole-tensor `Task` objects compatible with `NativeTrainingExecutor`.
  - Appends optimizer updates via `append_whole_tensor_optimizer(...)` (supporting `adam` / `adamw`, `muon`, and `sgd` from `compiled.optimizer_spec`).
  - Returns `(StepPlan, initial_weights, optimizer_moments)` ready for `NativeTrainingExecutor.compile(plan)` or CPU execution.
- Wire `ygaraty train diloco --recipe <any_declarative_recipe>` to use `lower_shape_tape_to_step_plan()` when the recipe is declarative (falling back to `TransformerTierSpec` only for legacy `--tier` presets or encoder-decoder recipes until Phase 3).
- Add numerical parity tests verifying that `lower_shape_tape_to_step_plan()` produces identical loss and parameter updates as the reference CPU runtime (`execute_plan`) for:
  1. Custom MLP with MSE loss
  2. ConvNet with cross-entropy loss
  3. Causal Transformer with `mha_causal` + cross-entropy loss

### Acceptance Criteria
- Modifying a layer, activation, or loss in a JSON or `ModelSpec` recipe actually changes the compiled GPU/CPU `StepPlan` (no silent fallback to a hardcoded architecture).
- CPU and native GPU (when available) parity tests pass within `rtol=1e-4, atol=1e-4`.

---

## Phase 3 · Named Wires (`in` / `out`) for Arbitrary DAGs

**Objective:** Lift the sequential + residual restriction so declarative JSON/TOML and `ModelSpec` can express arbitrary computation DAGs.

### Deliverables
- Extend `declarative.py` and `ygaraty/spec.py` layer entries with optional:
  - `in` / `inputs`: tensor alias (string) or list of aliases (e.g. `["gate", "up"]` or `["dec_h", "enc_out"]`).
  - `out` / `as`: bind the layer's output tensor to a named alias in the local/block scope.
- Add binary / multi-input & cross-attention ops to declarative lowering:
  - `add`, `mul`, `concat_columns`, `mha_cross`
- Add `Branch` / `Parallel` combinator in `ygaraty/spec.py` for ergonomic gated blocks (e.g. SwiGLU) and skip connections.
- Rewrite `recipes/transformer_translation.json` as an explicit Encoder-Decoder declarative DAG using named wires (`enc_out` fed into decoder `mha_cross`).
- Unit tests covering U-Net skip connections, gated MLP (`mul`), multi-loss graphs, and Encoder-Decoder cross-attention.

### Acceptance Criteria
- `recipes/transformer_translation.json` compiles directly to `ShapeTape` with no `"kind": "transformer"` preset.
- Invalid or undefined wire references raise clear, actionable `ValueError` messages.

---

## Phase 4 · Generic `StageBoundary` & Cost-Model Partitioning on `ShapeTape`

**Objective:** Allow Alpa / 1F1B pipeline planning and execution (`ygaraty train plan`, `ygaraty train pipeline`) to split **any** `ShapeTape` across heterogeneous GPUs, rather than assuming a uniform stack of Transformer layers.

### Deliverables
- Add `StageBoundary(name=None)` marker (and automatic boundary markers around each iteration of `Repeat`) recorded on `CompiledDeclarativeTape.stage_boundaries`.
- Add `profile_shape_tape_blocks(compiled: CompiledDeclarativeTape)` in `ygaraty/compiler/graph/cost.py` computing per-block FLOPs, parameter bytes, activation bytes, and inter-stage boundary tensor bytes directly from `tape.nodes` and `tape.shapes`.
- Connect `ygaraty train plan` to use `profile_shape_tape_blocks()` for arbitrary declarative recipes (so ConvNets, ResNets, MoEs, and custom Transformers all get heterogeneous VRAM/bandwidth-aware stage plans).
- Add generic stage slicing (`slice_shape_tape_stage(compiled, start_boundary, end_boundary)`) so `1F1B` stages compile directly from the partitioned `ShapeTape`.

### Acceptance Criteria
- `ygaraty train plan --recipe recipes/convnet_fashion_mnist.json` and `recipes/causal_lm_100m.json` both produce valid stage plans derived purely from `ShapeTape` block profiles.
- Multi-stage 1F1B forward/backward matches single-stage loss and gradients on a 2-stage synthetic test.

---

## Phase 5 · Modern Differentiable Primitives (`rms_norm`, `silu`, `rope`)

**Objective:** Enable declarative recipes and `ygaraty.spec` to express modern LLM architectures (Llama, Qwen, Gemma) natively across Metal, Vulkan, ROCm/HIP, and CPU.

### Deliverables
- Add forward + reverse-mode autodiff ops to `ygaraty/compiler/graph/tape.py` and CPU reference kernels in `ygaraty/runtime/kernels.py`:
  - `rms_norm` / `rms_norm_backward`
  - `silu` / `silu_backward`
  - `rope` / `rope_backward`
- Add single-source GPU kernels in `ygaraty/backends/native/training/kernel_codegen.py` and regenerate `metal_training.metal`, `vulkan_training.comp`, and `hip_training.hip` (verified via `tools/native/generate_training_kernels.py --check`).
- Expose `RMSNorm`, `Activation("silu")`, `RoPE` in `ygaraty/spec.py` and `ygaraty/compiler/graph/declarative.py`.
- Add a bundled example recipe `recipes/llama_tiny.json` (using `RMSNorm` + `RoPE` + `CausalMHA` + `SwiGLU` via named wires + `CrossEntropy` + `Muon`).

### Acceptance Criteria
- Finite-difference gradient checks pass for `rms_norm`, `silu`, and `rope`.
- `generate_training_kernels.py --check` passes.
- `recipes/llama_tiny.json` compiles to `ShapeTape`, lowers to a native `StepPlan`, and executes forward + backward + optimizer step cleanly.

---

## Execution Order Summary

| Phase | Focus | Primary Files | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | File-based CLI + declarative `ShapeTape` compiler + bundled JSON recipes | `declarative.py`, `recipe_loader.py`, `recipes/*.json` | **Done** |
| **Phase 1** | Typed Python DSL (`ygaraty.spec`) with 1-to-1 JSON/TOML round-trip | `ygaraty/spec.py`, `tests/core/test_spec_dsl.py` | **Done** |
| **Phase 2** | Generic `ShapeTape` → native GPU `StepPlan` lowering | `declarative.py` / `native_lowering.py`, `native_cli.py` | **Done** |
| **Phase 3** | Named wires (`in`/`out`) for arbitrary DAGs (SwiGLU, Enc-Dec, skips) | `declarative.py`, `ygaraty/spec.py`, `recipes/transformer_translation.json` | **Done** |
| **Phase 4** | `StageBoundary` + generic `ShapeTape` block cost profiling & 1F1B slicing | `cost.py`, `partitioner.py`, `native_cli.py` | **Done** |
| **Phase 5** | Differentiable `rms_norm`, `silu`, `rope` + single-source GPU codegen | `tape.py`, `kernels.py`, `kernel_codegen.py`, `recipes/llama_tiny.json` | **Done** |
