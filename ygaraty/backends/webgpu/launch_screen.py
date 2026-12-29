"""Backwards-compatible alias for `ygaraty.serving.launch_screen`."""

import sys
import ygaraty.serving.launch_screen as _target

sys.modules[__name__] = _target
