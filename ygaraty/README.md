# Ygaraty implementation

This directory contains the Python implementations, native GPU backends, and
browser assets.

- `compiler`, `analysis`, `runtime`: Tape/ShapeTape graphs, Stage Image IR v2,
  heterogeneous planners, kernel registry, and local execution.
- `serving`: backend-neutral CLI, launcher, daemon, SSH fleet/split
  orchestration, model registry (`models.toml`), OpenAI/Chat HTTP coordinators
  (`server.py`, `http_api.py`, `native_http.py`), and contributor protocol.
- `checkpoints`: backend-neutral GGUF & safetensors readers, family metadata,
  tokenizers, and chat templates.
- `models`, `multimodal`: Tape/Stage-IR model recipes and vision encoders.
- `training`, `datasets`: distributed training algorithms (DiLoCo, 1F1B
  pipeline, collectives, Alpa planning) and dataset helpers.
- `backends/native`: native Metal, Vulkan, and ROCm/HIP agents, training
  executors (`training/`), specialized in-process engines (`engines/`), and
  quarantined 0.8B prototypes (`legacy/`).
- `backends/webgpu`: WebGPU browser assets, JSON v3 graph compiler
  (`distribution.py`), model bundles, and WebGPU `backend_contracts` adapters
  (with backwards-compatible module aliases to `ygaraty.serving` and
  `ygaraty.checkpoints`).
- `backend_contracts`, `inference_support`, `inference`: shared host/backend
  interfaces and lightweight utilities.
- `bench`, `reference`, `verification`, `parity`: kernel profiler, model audit,
  and numerical validation helpers.

Install from the repository root with `pip install -e '.[server,prepare]'`.
See [Python usage](../docs/python-api.md) and
[Architecture](../docs/architecture.md).
