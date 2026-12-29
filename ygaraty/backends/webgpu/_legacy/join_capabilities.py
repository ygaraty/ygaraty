"""Backwards-compatible alias for `ygaraty.serving.join_capabilities`."""

import sys
import ygaraty.serving.join_capabilities as _target

sys.modules[__name__] = _target
