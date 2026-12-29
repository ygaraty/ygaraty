"""Backwards-compatible alias for `ygaraty.checkpoints.preparation`."""

import sys
import ygaraty.checkpoints.preparation as _target

sys.modules[__name__] = _target
