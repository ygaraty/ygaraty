"""Backwards-compatible alias for `ygaraty.serving.server`."""

import sys
import ygaraty.serving.server as _target

sys.modules[__name__] = _target
