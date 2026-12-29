"""Backwards-compatible alias for `ygaraty.checkpoints.safetensors_index`."""

import sys
import ygaraty.checkpoints.safetensors_index as _target

sys.modules[__name__] = _target
