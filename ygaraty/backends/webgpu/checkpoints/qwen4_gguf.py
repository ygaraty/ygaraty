"""Backwards-compatible alias for `ygaraty.checkpoints.qwen4_gguf`."""

import sys
import ygaraty.checkpoints.qwen4_gguf as _target

sys.modules[__name__] = _target
