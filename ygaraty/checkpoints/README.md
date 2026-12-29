# Local checkpoint loading

Backend-neutral GGUF and safetensors readers, model family descriptors,
packed tensor ranges, tokenizers, chat templates, and preparation helpers.

- **GGUF loaders:** `gguf_metadata.py`, `gguf_remote.py`, `kquant.py`,
  `families.py`, `dense_gguf.py`, `moe_gguf.py`, `qwen35_gguf.py`,
  `qwen3moe_gguf.py`, `qwen3next_gguf.py`, `qwen4_gguf.py`, `qwen4_ple.py`,
  `qwen4_tokenizer.py`, `kolibri_gguf.py`, `inkling2_gguf.py`, `phi4_kernels.py`,
  `kyse.py`.
- **Safetensors & sources:** `safetensors_index.py`, `source.py`,
  `chat_template.py`, `preparation.py`.

This package has no cloud/platform imports. Qwen3-Next remains admission-only
and cannot produce a serving bundle. Backwards-compatible `sys.modules` aliases
remain under `ygaraty.backends.webgpu.checkpoints`.
