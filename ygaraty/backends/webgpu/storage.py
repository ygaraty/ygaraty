"""Backwards-compatible alias for `ygaraty.serving.storage`."""

import sys
import ygaraty.serving.storage as _target

sys.modules[__name__] = _target
