"""Backwards-compatible alias for `ygaraty.serving.history`."""

import sys
import ygaraty.serving.history as _target

sys.modules[__name__] = _target
