# Qwen Inference Tape Recipes

Declarative `ShapeTape` model recipes for the Qwen family, kept separate from the model-agnostic compiler lowering passes in `ygaraty.compiler`.

- [`qwen4_tape.py`](qwen4_tape.py): `build_qwen4_tape()` — Qwen4-35B-A3B hybrid MoE + DeltaNet + QSA sparse attention + PLE + MTP/DFlash2 `ShapeTape` recipe (lowers via `ygaraty.compiler.tape_inference.lower_tape_to_stage_ir()` + `ygaraty.compiler.kernel_registry.link_stage_image()`).
- [`qwen35_tape.py`](qwen35_tape.py): `compile_qwen35_stage()` / `compile_qwen35_distribution()` — Qwen3.5 and Qwen3-MoE `ShapeTape` distribution entry points.
