"""Backwards-compatible alias for `ygaraty.compiler.graph.sequence`."""

import sys
import ygaraty.compiler.graph.sequence as _target

sys.modules[__name__] = _target
