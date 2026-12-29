"""Backwards-compatible alias for `ygaraty.serving.prepared`."""

import sys
import ygaraty.serving.prepared as _target

sys.modules[__name__] = _target
