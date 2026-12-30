"""Model families: which execution path runs a checkpoint, and what it checks first.

A family owns one WebGPU stage implementation, its GGUF loader and reference, its device self-test cases and
its chat format. Onboarding a checkpoint means finding its family (`detect`) and passing that family's checks
(`check`); a new architecture is a new family, not a copy of an existing one.

- `qwen35`: Qwen3.5 text models (3 DeltaNet layers per full-attention layer): Qwen3.5-9B, S5-nano.
  Stage `qwen35_gpu.mjs`, loader `qwen35_gguf.py`.
- `dense`: dense decoder-only transformers of the Llama shape (RMSNorm, grouped-query attention with RoPE,
  SwiGLU FFN, no biases), as llama.cpp stores them (`llama`, `granite`, `mistral`, `phi3` GGUF architectures).
  Stage `dense_gpu.mjs`, loader `dense_gguf.py`. Granite's attention multiplier is supported; its
  embedding, residual and logit multipliers must be 1 (true of Granite 4). `phi3` (Phi-4) stores Q/K/V as one
  `attn_qkv` and gate/up as one `ffn_up` (the loader serves their row ranges as separate tensors) and its Q/K
  rows unpermuted, so RoPE rotates halves (`rope_pairs`).
- `kolibri1`: Aleph Alpha's Kolibri-1, a mixture of experts in every layer (top-k of many experts by a biased
  sigmoid router, plus a shared expert), per-head Q/K norms, norms after attention and after the MLP, and
  sliding-window attention with RoPE alternating with global attention without it. Our own GGUF
  (`kolibri_convert.py`; llama.cpp has no such architecture). Stage `kolibri_gpu.mjs`, loader `kolibri_gguf.py`.
- `qwen3moe`: Qwen3 mixture-of-experts text models (Qwen3-Coder-30B-A3B, DO-80): full causal grouped-query
  attention with per-head Q/K norms and RoPE over halves, and in every layer the top k of many experts by a
  softmax router, renormalized (`norm_topk_prob`), without a shared expert or post-branch norms; hidden and
  query widths differ. llama.cpp's GGUF (`qwen3moe`). Loader `qwen3moe_gguf.py`; stage `kolibri_gpu.mjs` (its qwen3moe profile).
- `qwen3next`: Qwen3-Next hybrid MoE text models (Qwen3-Coder-Next): Gated DeltaNet layers with one gated
  full-attention layer every `full_attention_interval`, and in every layer softmax-routed experts plus a shared
  expert scaled by a sigmoid gate. llama.cpp's legacy layout (see `Qwen3Next`). Loader and NumPy reference
  `qwen3next_gguf.py`; **no stage yet**: `check` (= `admit` + the stage's finding) always reports that, so
  `inspect` never calls it compatible and `load_model` refuses it.
- `inkling2`: Thinking Machines' Inkling 2 Mini (`inkling2_loop` GGUF from ggml-org): a looped decoder (24 stored
  layers, 48 visits per token), block attention residuals, attention without RoPE (relative-position bias, sink,
  output gate, Q/K clips) with short convolutions, and sigmoid-routed experts in every layer (DO-95). Loader and
  NumPy reference `inkling2_gguf.py`; **no stage yet**, admission only as for `qwen3next`.
"""

import json
from pathlib import Path


from .family_base import PACKED as PACKED, Family as Family, finding as finding
from .family_dense import (
    DENSE_ARCHITECTURES as DENSE_ARCHITECTURES,
    Dense as Dense,
    Qwen4 as Qwen4,
    Qwen35 as Qwen35,
    _rope_theta as _rope_theta,
    _tensor_findings as _tensor_findings,
)
from .family_loop import (
    INKLING2_KINDS as INKLING2_KINDS,
    INKLING2_STAGE as INKLING2_STAGE,
    Inkling2 as Inkling2,
    check_loop_splits as check_loop_splits,
    loop_placement as loop_placement,
)
from .family_moe import (
    FAST as FAST,
    KOLIBRI_LAYER_TYPES as KOLIBRI_LAYER_TYPES,
    QWEN3MOE_ARCHITECTURES as QWEN3MOE_ARCHITECTURES,
    QWEN3NEXT_STAGE as QWEN3NEXT_STAGE,
    Kolibri as Kolibri,
    Qwen3Moe as Qwen3Moe,
    Qwen3Next as Qwen3Next,
    _kolibri_tensor_findings as _kolibri_tensor_findings,
    _qwen3moe_tensor_findings as _qwen3moe_tensor_findings,
    _qwen3next_tensor_findings as _qwen3next_tensor_findings,
)

FAMILIES = {
    "qwen4": Qwen4("qwen4", None),
    "qwen35": Qwen35("qwen35", "qwen35_gpu.mjs"),
    "dense": Dense("dense", "dense_gpu.mjs"),
    "kolibri1": Kolibri("kolibri1", "kolibri_gpu.mjs"),
    "qwen3moe": Qwen3Moe("qwen3moe", "kolibri_gpu.mjs"),
    "qwen3next": Qwen3Next("qwen3next", None),
    "inkling2": Inkling2("inkling2", INKLING2_STAGE),
}


def detect(config, header=None):
    """The family that runs this checkpoint (by its config, and its GGUF architecture when given)."""
    arch = header.architecture() if header is not None else None
    text = config.get("text_config", config)
    if arch == "qwen4exp" or any(
        str(document.get("model_type", "")).startswith("qwen4")
        for document in (config, text)
    ):
        return FAMILIES["qwen4"]
    if arch == "inkling2_loop" or config.get("model_type") == "inkling2_loop":
        return FAMILIES["inkling2"]
    if (
        arch == "qwen3next" or text.get("model_type") == "qwen3_next"
    ):  # before qwen35: both have DeltaNet keys
        return FAMILIES["qwen3next"]
    if (
        arch == "qwen35"
        or text.get("model_type", "").startswith("qwen3_5")
        or "linear_num_value_heads" in text
    ):
        return FAMILIES["qwen35"]
    if arch in ("kolibri1", "bienenelfe1") or config.get("model_type") in ("kolibri1", "bienenelfe1"):
        return FAMILIES["kolibri1"]
    if (
        arch in QWEN3MOE_ARCHITECTURES
        or config.get("model_type") in QWEN3MOE_ARCHITECTURES.values()
    ):
        return FAMILIES["qwen3moe"]
    if (
        arch in DENSE_ARCHITECTURES
        or config.get("model_type") in DENSE_ARCHITECTURES.values()
    ):
        return FAMILIES["dense"]
    raise ValueError(
        f"No model family runs architecture {arch or config.get('model_type')!r} yet: "
        "add one (see ygaraty/backends/webgpu/checkpoints/README.md)"
    )


def load_model(gguf, config_path, *, tensor_only=False):
    """The checkpoint's loader for its family: `qwen35_gguf.Model`, `dense_gguf.Model` or `kolibri_gguf.Model`
    (all expose `family`, `config.layers`, `config.manifest()`, `layer_type(i)`, `layer_tensors(i)`,
    `validate_webgpu()`)."""
    config = json.loads(Path(config_path).read_text())
    name = detect(config).name
    if name == "qwen4":
        raise ValueError(
            "Qwen4 uses native WebGPU contributors ('ygaraty launch qwen4-35B-A3B'), "
            "not the browser launch bundle loader."
        )
    if name == "inkling2":
        raise ValueError(
            "inkling2 stages are prepared from GGUF headers (preparation.prepare_inkling2_session); its loader and "
            "NumPy reference are inkling2_gguf.Model (DO-95)"
        )
    if name == "qwen3next":
        if QWEN3NEXT_STAGE is None:
            raise ValueError(
                "qwen3next has no WebGPU stage yet (admission only): its loader and NumPy reference are "
                "qwen3next_gguf.Model; see ygaraty/backends/webgpu/checkpoints/README.md"
            )
        from ygaraty.checkpoints import qwen3next_gguf

        return qwen3next_gguf.Model(gguf, config_path, tensor_only=tensor_only)
    if name == "kolibri1":
        from ygaraty.checkpoints import kolibri_gguf

        return kolibri_gguf.Model(gguf, config_path, tensor_only=tensor_only)
    if name == "qwen3moe":
        from ygaraty.checkpoints import qwen3moe_gguf

        return qwen3moe_gguf.Model(gguf, config_path, tensor_only=tensor_only)
    if name == "dense":
        from ygaraty.checkpoints import dense_gguf

        return dense_gguf.Model(gguf, config_path, tensor_only=tensor_only)
    from ygaraty.checkpoints import qwen35_gguf

    return qwen35_gguf.Model(gguf, config_path, tensor_only=tensor_only)
