"""Backwards-compatible alias for `ygaraty.checkpoints.qwen3next_gguf`."""

import sys
import ygaraty.checkpoints.qwen3next_gguf as _target

sys.modules[__name__] = _target
