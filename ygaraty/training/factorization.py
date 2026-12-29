"""Backwards-compatible alias for `ygaraty.training.experimental.factorization`."""

import sys
import ygaraty.training.experimental.factorization as _target

sys.modules[__name__] = _target
