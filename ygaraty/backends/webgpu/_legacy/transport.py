"""Backwards-compatible alias for `ygaraty.serving.transport`."""

import sys
import ygaraty.serving.transport as _target

sys.modules[__name__] = _target
