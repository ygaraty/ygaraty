"""Backwards-compatible alias for `ygaraty.serving.session_view`."""

import sys
import ygaraty.serving.session_view as _target

sys.modules[__name__] = _target
