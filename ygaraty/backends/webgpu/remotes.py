"""Backwards-compatible alias for `ygaraty.serving.remotes`."""

import sys
import ygaraty.serving.remotes as _target

sys.modules[__name__] = _target
