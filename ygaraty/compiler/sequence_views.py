"""Backwards-compatible alias for `ygaraty.compiler.graph.sequence_views`."""

import sys
import ygaraty.compiler.graph.sequence_views as _target

sys.modules[__name__] = _target
