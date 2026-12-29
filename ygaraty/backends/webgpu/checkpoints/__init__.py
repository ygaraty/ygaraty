"""Backwards-compatible alias for `ygaraty.checkpoints`."""

import sys
import ygaraty.checkpoints as _target

sys.modules[__name__] = _target
