"""Backwards-compatible alias for `ygaraty.serving.profiles`."""

import sys
import ygaraty.serving.profiles as _target

sys.modules[__name__] = _target
