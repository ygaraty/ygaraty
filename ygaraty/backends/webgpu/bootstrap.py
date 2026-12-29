"""Backwards-compatible alias for `ygaraty.serving.bootstrap`."""

import sys
import ygaraty.serving.bootstrap as _target

sys.modules[__name__] = _target
