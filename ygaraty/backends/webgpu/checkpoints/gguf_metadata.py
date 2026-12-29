"""Backwards-compatible alias for `ygaraty.checkpoints.gguf_metadata`."""

import sys
import ygaraty.checkpoints.gguf_metadata as _target

sys.modules[__name__] = _target
