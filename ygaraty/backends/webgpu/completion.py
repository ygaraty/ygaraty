"""Backwards-compatible alias for `ygaraty.serving.completion`."""

import sys
import ygaraty.serving.completion as _target

sys.modules[__name__] = _target
