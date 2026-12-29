"""Backwards-compatible alias for `ygaraty.serving.lan`."""

import sys
import ygaraty.serving.lan as _target

sys.modules[__name__] = _target
