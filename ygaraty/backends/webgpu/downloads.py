"""Backwards-compatible alias for `ygaraty.serving.downloads`."""

import sys
import ygaraty.serving.downloads as _target

sys.modules[__name__] = _target
