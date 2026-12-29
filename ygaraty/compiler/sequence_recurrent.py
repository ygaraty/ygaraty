"""Backwards-compatible alias for `ygaraty.compiler.graph.sequence_recurrent`."""

import sys
import ygaraty.compiler.graph.sequence_recurrent as _target

sys.modules[__name__] = _target
