"""Backwards-compatible alias for `ygaraty.serving.conversations`."""

import sys
import ygaraty.serving.conversations as _target

sys.modules[__name__] = _target
