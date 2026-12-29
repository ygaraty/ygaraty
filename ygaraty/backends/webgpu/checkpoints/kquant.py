"""Backwards-compatible alias for `ygaraty.checkpoints.kquant`."""

import sys
import ygaraty.checkpoints.kquant as _target

sys.modules[__name__] = _target
