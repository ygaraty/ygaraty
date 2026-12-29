"""Backwards-compatible alias for `ygaraty.checkpoints.inkling2_gguf`."""

import sys
import ygaraty.checkpoints.inkling2_gguf as _target

sys.modules[__name__] = _target
