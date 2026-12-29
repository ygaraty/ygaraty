"""Backwards-compatible alias for `ygaraty.serving.sharing`."""

import sys
import ygaraty.serving.sharing as _target

sys.modules[__name__] = _target
