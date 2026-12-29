"""Backwards-compatible alias for `ygaraty.backends.native.training.executor`."""

import sys
import ygaraty.backends.native.training.executor as _target

sys.modules[__name__] = _target
