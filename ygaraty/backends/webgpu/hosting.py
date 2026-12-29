"""Backwards-compatible alias for `ygaraty.serving.hosting`."""

import sys
import ygaraty.serving.hosting as _target

sys.modules[__name__] = _target
