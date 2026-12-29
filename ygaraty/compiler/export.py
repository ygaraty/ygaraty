"""Backwards-compatible alias for `ygaraty.compiler.graph.export`."""

import sys
import ygaraty.compiler.graph.export as _target

sys.modules[__name__] = _target
