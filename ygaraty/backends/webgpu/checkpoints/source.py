"""Backwards-compatible alias for `ygaraty.checkpoints.source`."""

import sys
import ygaraty.checkpoints.source as _target

sys.modules[__name__] = _target
