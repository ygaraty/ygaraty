"""Backwards-compatible alias for `ygaraty.serving.terminal_tools`."""

import sys
import ygaraty.serving.terminal_tools as _target

sys.modules[__name__] = _target
