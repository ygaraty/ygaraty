"""Backwards-compatible alias for `ygaraty.serving.memory`."""

import sys
import ygaraty.serving.memory as _target

sys.modules[__name__] = _target
