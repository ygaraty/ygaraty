"""Backwards-compatible alias for `ygaraty.serving.cli`."""

import sys
import ygaraty.serving.cli as _target

sys.modules[__name__] = _target
