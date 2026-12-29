"""Backwards-compatible alias for `ygaraty.checkpoints.gguf_remote`."""

import sys
import ygaraty.checkpoints.gguf_remote as _target

sys.modules[__name__] = _target
