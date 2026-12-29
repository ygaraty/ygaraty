"""Backwards-compatible alias for `ygaraty.backends.native.engines.pascal_launch`."""

import sys
import ygaraty.backends.native.engines.pascal_launch as _target

sys.modules[__name__] = _target
