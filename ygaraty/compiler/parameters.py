"""Backwards-compatible alias for `ygaraty.compiler.graph.parameters`."""

import sys
import ygaraty.compiler.graph.parameters as _target

sys.modules[__name__] = _target
