"""Backwards-compatible alias for `ygaraty.serving.managed`."""

import sys
import ygaraty.serving.managed as _target

sys.modules[__name__] = _target
