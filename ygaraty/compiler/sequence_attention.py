"""Backwards-compatible alias for `ygaraty.compiler.graph.sequence_attention`."""

import sys
import ygaraty.compiler.graph.sequence_attention as _target

sys.modules[__name__] = _target
