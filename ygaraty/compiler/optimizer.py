"""Backwards-compatible alias for `ygaraty.compiler.graph.optimizer`."""

import sys
import ygaraty.compiler.graph.optimizer as _target

sys.modules[__name__] = _target
