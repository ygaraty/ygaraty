"""Backwards-compatible alias for `ygaraty.compiler.graph.muon`."""

import sys
import ygaraty.compiler.graph.muon as _target

sys.modules[__name__] = _target
