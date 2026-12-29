# Model builders

Public Tape, ShapeTape, and Stage Image IR v2 model recipes:

- **Inference recipes:** `qwen/` (`qwen35_tape.py`, `qwen35_direct.py`,
  `qwen3moe_tape.py`, `qwen4_tape.py`, `qwen_vision_tape.py`),
  `bienenelfe_tape.py`, `inkling2_tape.py`, `muse_glimmer_tape.py`.
- **Training & reference graphs:** `transformer.py`,
  `transformer_translation.py`, `lstm_translation.py`, `lstm_parameters.py`,
  `factorization.py`, `factorization_sharded.py`, `synthetic.py`,
  `initialization.py`, `layer_variants.py`.

Specialized in-process native GPU runners (`muse_glimmer_runner.py`,
`muse_dflash2.py`, `pascal_runner.py`) live in `ygaraty.backends.native.engines`.
