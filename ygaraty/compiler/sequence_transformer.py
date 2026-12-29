"""Backwards-compatible alias for `ygaraty.compiler.graph.sequence_transformer`."""

import sys
import ygaraty.compiler.graph.sequence_transformer as _target

sys.modules[__name__] = _target
