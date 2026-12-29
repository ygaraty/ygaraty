"""Backwards-compatible alias for `ygaraty.serving.turn`."""

import sys
import ygaraty.serving.turn as _target

sys.modules[__name__] = _target
