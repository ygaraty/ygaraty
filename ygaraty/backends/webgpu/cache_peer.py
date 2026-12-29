"""Backwards-compatible alias for `ygaraty.serving.cache_peer`."""

import sys
import ygaraty.serving.cache_peer as _target

sys.modules[__name__] = _target
