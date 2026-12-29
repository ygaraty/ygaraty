"""Backwards-compatible alias for `ygaraty.serving.remote_peer`."""

import sys
import ygaraty.serving.remote_peer as _target

sys.modules[__name__] = _target
