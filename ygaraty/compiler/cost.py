"""Backwards-compatible alias for `ygaraty.compiler.graph.cost`."""

import sys
import ygaraty.compiler.graph.cost as _target

sys.modules[__name__] = _target
