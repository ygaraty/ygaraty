"""Backwards-compatible alias for `ygaraty.runtime.experimental.budget`."""

import sys
import ygaraty.runtime.experimental.budget as _target

sys.modules[__name__] = _target
