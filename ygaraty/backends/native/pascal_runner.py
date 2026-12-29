"""Backwards-compatible alias for `ygaraty.backends.native.engines.pascal_runner`."""

import sys
import ygaraty.backends.native.engines.pascal_runner as _target

sys.modules[__name__] = _target
