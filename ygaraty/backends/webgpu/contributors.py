"""Backwards-compatible alias for `ygaraty.serving.contributors`."""

import sys
import ygaraty.serving.contributors as _target

sys.modules[__name__] = _target
