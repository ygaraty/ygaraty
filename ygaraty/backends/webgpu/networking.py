"""Backwards-compatible alias for `ygaraty.serving.networking`."""

import sys
import ygaraty.serving.networking as _target

sys.modules[__name__] = _target
