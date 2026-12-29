"""Backwards-compatible alias for `ygaraty.serving.health`."""

import sys
import ygaraty.serving.health as _target

sys.modules[__name__] = _target
