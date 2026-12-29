"""Backwards-compatible alias for `ygaraty.serving.workspaces`."""

import sys
import ygaraty.serving.workspaces as _target

sys.modules[__name__] = _target
