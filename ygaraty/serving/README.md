# Ygaraty serving & control plane

Backend-neutral CLI, coordinator, session lifecycle, SSH fleet management, and
OpenAI/Chat HTTP serving.

## Key modules

- **CLI & launch:** `cli.py`, `launch.py`, `launch_screen.py`, `bootstrap.py`,
  `completion.py`, `profiles.py`, `terminal_chat.py`, `terminal_tools.py`.
- **Model registry & caching:** `model_registry.py`, `models.toml`,
  `models_cache.py`, `storage.py`, `downloads.py`, `cache_clear.py`,
  `cache_peer.py`, `workspaces.py`.
- **HTTP coordinators:**
  - `server.py` + `http_api.py`: FastAPI/Uvicorn coordinator backed by
    `ygaraty.backend_contracts`.
  - `native_http.py`: unified `ThreadingHTTPServer` OpenAI/Chat adapter
    (`native_openai_handler`, `AsyncNativeHttpServer`,
    `SingleWorkerLaunchStatus`) shared by Qwen4, Muse-Glimmer, and
    Pascal-Mini-Base native sessions.
- **Contributor protocol & session state** (promoted from
  `backends/webgpu/_legacy/`): `qwen_protocol.py`, `conversations.py`,
  `chat_slots.py`, `transport.py`, `prepared.py`, `join_capabilities.py`,
  `chat_contract.py`, `contributor_roster.py`, `model_artifacts.py`,
  `throughput.py`.
- **Fleet, SSH & split orchestration:** `daemon.py`, `managed.py`,
  `remotes.py`, `remote_peer.py`, `split_run.py`, `split_peer.py`,
  `selection.py`, `preview.py`, `dashboard.py`, `diagnostics.py`, `health.py`,
  `history.py`, `memory.py`, `recovery.py`, `sharing.py`, `lan.py`,
  `networking.py`, `contributor_tls.py`, `turn.py`.

Backwards-compatible `sys.modules` aliases remain in `ygaraty.backends.webgpu`
and `ygaraty.backends.webgpu._legacy` for existing external imports and tests.
