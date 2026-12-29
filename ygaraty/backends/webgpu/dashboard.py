"""Backwards-compatible alias for `ygaraty.serving.dashboard`."""

import sys
import ygaraty.serving.dashboard as _target

sys.modules[__name__] = _target
