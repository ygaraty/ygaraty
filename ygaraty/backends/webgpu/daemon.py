"""Backwards-compatible alias for `ygaraty.serving.daemon`."""

import sys
import ygaraty.serving.daemon as _target

sys.modules[__name__] = _target
