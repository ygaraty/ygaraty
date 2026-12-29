"""Backwards-compatible alias for `ygaraty.compiler.graph.plan`."""

import sys
import ygaraty.compiler.graph.plan as _target

sys.modules[__name__] = _target
