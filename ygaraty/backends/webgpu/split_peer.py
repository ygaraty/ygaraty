"""Backwards-compatible alias for `ygaraty.serving.split_peer`."""

import sys
import ygaraty.serving.split_peer as _target

sys.modules[__name__] = _target
