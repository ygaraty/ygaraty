"""Backwards-compatible alias for `ygaraty.checkpoints.dense_gguf`."""

import sys
import ygaraty.checkpoints.dense_gguf as _target

sys.modules[__name__] = _target
