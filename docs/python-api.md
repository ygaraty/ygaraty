# Python API (`Tape`, `ShapeTape`, `ModelSpec`)

Ygaraty exposes two complementary Python authoring levels:
1. **`ygaraty.spec` (`ModelSpec`)** — High-level, typed, immutable building blocks that compile directly to `ShapeTape` and round-trip 1-to-1 with `.json`/`.toml` recipe files.
2. **`Tape` & `ShapeTape`** — Low-level tensor DAG API for custom graphs, explicit autodiff, distributed collectives, and stateful inference.

---

## `Tape` vs. `ShapeTape`

| Aspect | `Tape` (`compiler/graph/tape.py`) | `ShapeTape` (`compiler/graph/shapes.py`) |
| :--- | :--- | :--- |
| **Storage** | Holds concrete NumPy arrays in `tape.values` (`input()`, `parameter()`) | Metadata only (shapes, dtypes, initializers) — zero RAM weight allocation |
| **Persistent state** | Stateless DAG | `declare_state(name, shape, dtype=...)` for KV caches, recurrent states, optimizer moments |
| **Custom StageIR ops** | Internal `_op()` | Public `tape.op(op, inputs, shape, attrs=...)` |
| **Autodiff (`backward`)** | Yes | Yes (inherits every `Tape` op and `tape.backward()`) |
| **Primary use** | Small graphs, unit tests, immediate CPU `evaluate(tape)` | Large models, `ModelSpec` compilation, GPU `StepPlan` & `StageImageV2` lowering |

---

## High-Level Typed DSL (`ygaraty.spec`)

Every class in `ygaraty.spec` is a frozen dataclass with `.to_dict()` / `.from_dict()` matching the declarative JSON/TOML schema:

- **Inputs:** `Input(shape, dtype="float32")`
- **Layers:** `Embedding`, `Linear`, `LayerNorm`, `RMSNorm`, `RoPE`, `CausalMHA`, `CrossMHA`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `Activation("relu" | "silu" | "sigmoid" | "tanh" | "softmax")`, `Dropout`, `Scale`
- **Combinators & DAG wires:**
  - `Residual(layers)` — residual skip connection `x + f(x)`
  - `Repeat(count, layers, prefix="l")` — repeated stack (also emits automatic stage boundaries)
  - `Parallel(branches, merge="add" | "mul" | "concat")` — multi-branch blocks (e.g. SwiGLU with `merge="mul"`)
  - `Add(inputs)`, `Mul(inputs)`, `ConcatColumns(inputs)` — explicit multi-input wire merges
  - `wire_in` / `wire_out` on any layer — arbitrary DAG wiring (skip connections, cross-attention, multi-head outputs)
  - `tie` on `Embedding` and `Linear` — explicit weight sharing (automatically transposes `(V, D)` → `(D, V)` for tied `lm_head`)
  - `StageBoundary(name=...)` — explicit pipeline cut-point marker
- **Losses:** `CrossEntropy(targets=..., label_smoothing=..., input=..., weight=...)`, `MSE(...)`, `Sum(...)` — pass a single loss or a list of losses for multi-task training; omit `loss` for inference-only graphs.
- **Optimizers:** `AdamW(...)`, `Muon(...)`, `SGD(...)`

```python
from ygaraty.spec import (
    Activation, AdamW, CrossEntropy, Input, Linear, MSE, ModelSpec, Parallel,
)

model = ModelSpec(
    name="multi-task-gated",
    inputs={
        "x": Input((4, 8)),
        "cls_targets": Input((4,), dtype="int32"),
        "reg_targets": Input((4, 2)),
    },
    layers=[
        Parallel(
            [
                [Linear(16, bias=False, name="w_gate"), Activation("silu")],
                [Linear(16, bias=False, name="w_up")],
            ],
            merge="mul",
            wire_out="h",
        ),
        Linear(5, name="cls_head", wire_in="h", wire_out="cls_logits"),
        Linear(2, name="reg_head", wire_in="h", wire_out="reg_pred"),
    ],
    loss=[
        CrossEntropy(targets="cls_targets", input="cls_logits", weight=1.0),
        MSE(targets="reg_targets", input="reg_pred", weight=0.25),
    ],
    optimizer=AdamW(lr=1e-3),
)

# Compile to ShapeTape, lower to native GPU StepPlan, or save to JSON:
compiled = model.compile(backward=True)
plan, weights, moments = model.to_step_plan(seed=2026)
model.save("my_model.json")
```

---

## Low-Level `Tape` (Inference & Differentiable Graphs)

### Forward-only inference on `Tape`

```python
import numpy as np
from ygaraty import Tape
from ygaraty.runtime import evaluate

tape = Tape()
x = tape.input("x", [[1.0, 2.0, 3.0, 4.0]])
w = tape.parameter("w", np.eye(4, dtype=np.float32))
g = tape.parameter("g", np.ones((1, 4), dtype=np.float32))
y = tape.silu(tape.matmul(tape.rms_norm(x, g), w))

values = evaluate(tape)
print(values[y])
```

### Differentiable training + first-class collectives

```python
from ygaraty.compiler import Tape, split, with_optimizer
from ygaraty.runtime.local import execute_plan

tape = Tape()
x = tape.input("x", [[1.0, 2.0]])
w = tape.parameter("w", [[0.1], [0.2]])
y = tape.all_reduce(tape.matmul(tape.copy_to_parallel_region(x, world_size=2), w), world_size=2)
loss = tape.sum(y)
tape.backward(loss)

tasks = split(tape, tile_size=2)
tasks, updated = with_optimizer(tasks, tape.shapes, tape.parameters, tape.gradients, tile_size=2, learning_rate=0.05)
```
