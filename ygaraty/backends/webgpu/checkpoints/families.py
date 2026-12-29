"""Backwards-compatible alias for `ygaraty.checkpoints.families`."""

import sys
import ygaraty.checkpoints.families as _target

sys.modules[__name__] = _target
