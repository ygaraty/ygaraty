"""Backwards-compatible alias for `ygaraty.runtime.experimental.capture`."""

import sys
import ygaraty.runtime.experimental.capture as _target

sys.modules[__name__] = _target
