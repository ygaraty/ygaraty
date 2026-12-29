"""Backwards-compatible alias for `ygaraty.serving.launch`."""

import sys
import ygaraty.serving.launch as _target

sys.modules[__name__] = _target
