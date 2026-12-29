"""Backwards-compatible alias for `ygaraty.serving.cache_clear`."""

import sys
import ygaraty.serving.cache_clear as _target

sys.modules[__name__] = _target
