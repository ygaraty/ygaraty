"""Backwards-compatible alias for `ygaraty.compiler.graph.shapes`."""

import sys
import ygaraty.compiler.graph.shapes as _target

sys.modules[__name__] = _target
