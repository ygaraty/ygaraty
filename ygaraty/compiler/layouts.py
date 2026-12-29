"""Backwards-compatible alias for `ygaraty.compiler.graph.layouts`."""

import sys
import ygaraty.compiler.graph.layouts as _target

sys.modules[__name__] = _target
