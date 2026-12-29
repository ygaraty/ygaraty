"""Backwards-compatible alias for `ygaraty.serving.preview`."""

import sys
import ygaraty.serving.preview as _target

sys.modules[__name__] = _target
