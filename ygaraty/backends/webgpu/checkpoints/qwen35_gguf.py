"""Backwards-compatible alias for `ygaraty.checkpoints.qwen35_gguf`."""

import sys
import ygaraty.checkpoints.qwen35_gguf as _target

sys.modules[__name__] = _target
