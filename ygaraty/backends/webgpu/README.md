# WebGPU backend modules

WebGPU-specific compiler, browser runtime assets, model bundles, and
`ygaraty.backend_contracts` adapters.

- **Contracts & adapters:** `factory.py`, `session.py`, `handles.py`,
  `config.py`, `configuration.py`.
- **WebGPU graph & bundles:** `distribution.py`, `graph.py`, `buffers.py`,
  `operations.py`, `bundles.py`, `bundle_io.py`, `bundle_export.py`,
  `bundle_validation.py`, `catalog.py`, `preparation.py`.
- **Browser & contributor assets:** `browser_assets.py`, `browser/`,
  `contributors/`.

Backend-neutral CLI, coordinator, SSH fleet orchestration, and checkpoint
loading live in `ygaraty.serving` and `ygaraty.checkpoints`; thin `sys.modules`
aliases remain here (and under `_legacy/` and `checkpoints/`) for backwards
compatibility. Tests live in `tests/webgpu/`.
