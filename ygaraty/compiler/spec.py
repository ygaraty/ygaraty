"""Backwards-compatible alias for `ygaraty.compiler.graph.spec`."""

import sys
import ygaraty.compiler.graph.spec as _target

sys.modules[__name__] = _target
