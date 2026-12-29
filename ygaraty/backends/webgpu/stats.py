"""Backwards-compatible alias for `ygaraty.serving.stats`."""

import sys
import ygaraty.serving.stats as _target

sys.modules[__name__] = _target
