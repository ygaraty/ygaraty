"""Backwards-compatible alias for `ygaraty.serving.recovery`."""

import sys
import ygaraty.serving.recovery as _target

sys.modules[__name__] = _target
