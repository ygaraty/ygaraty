"""Backwards-compatible alias for `ygaraty.compiler.graph.convolution`."""

import sys
import ygaraty.compiler.graph.convolution as _target

sys.modules[__name__] = _target
