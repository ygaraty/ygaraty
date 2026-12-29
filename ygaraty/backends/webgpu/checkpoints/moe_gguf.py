"""Backwards-compatible alias for `ygaraty.checkpoints.moe_gguf`."""

import sys
import ygaraty.checkpoints.moe_gguf as _target

sys.modules[__name__] = _target
