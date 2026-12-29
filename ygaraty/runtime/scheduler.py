"""Backwards-compatible alias for `ygaraty.runtime.experimental.scheduler`."""

import sys
import ygaraty.runtime.experimental.scheduler as _target

sys.modules[__name__] = _target
