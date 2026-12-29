"""Backwards-compatible alias for `ygaraty.serving.diagnostics`."""

import sys
import ygaraty.serving.diagnostics as _target

sys.modules[__name__] = _target
