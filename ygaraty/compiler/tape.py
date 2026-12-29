"""Backwards-compatible alias for `ygaraty.compiler.graph.tape`."""

import sys
import ygaraty.compiler.graph.tape as _target

sys.modules[__name__] = _target
