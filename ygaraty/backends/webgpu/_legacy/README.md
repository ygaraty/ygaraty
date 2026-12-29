# Backwards-compatibility aliases (`_legacy`)

The live coordinator protocol, conversation batching, artifact validation, and
ASGI transport modules formerly housed here have been promoted to
`ygaraty.serving` (`qwen_protocol.py`, `conversations.py`, `chat_slots.py`,
`transport.py`, `prepared.py`, `join_capabilities.py`, `chat_contract.py`,
`contributor_roster.py`, `model_artifacts.py`, `throughput.py`).

Modules in this directory are thin `sys.modules` aliases pointing to
`ygaraty.serving.*` so existing external imports and tests remain intact.
