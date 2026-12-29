"""Backwards-compatible alias for `ygaraty.serving.status_command`."""

import sys
import ygaraty.serving.status_command as _target

sys.modules[__name__] = _target
