"""Backwards-compatible alias for `ygaraty.compiler.graph.tasks`."""

import sys
import ygaraty.compiler.graph.tasks as _target

sys.modules[__name__] = _target
