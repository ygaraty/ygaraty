"""Backwards-compatible alias for `ygaraty.checkpoints.phi4_kernels`."""

import sys
import ygaraty.checkpoints.phi4_kernels as _target

sys.modules[__name__] = _target
