"""Backwards-compatible alias for `ygaraty.serving.selection`."""

import sys
import ygaraty.serving.selection as _target

sys.modules[__name__] = _target
