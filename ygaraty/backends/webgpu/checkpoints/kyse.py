"""Backwards-compatible alias for `ygaraty.checkpoints.kyse`."""

import sys
import ygaraty.checkpoints.kyse as _target

sys.modules[__name__] = _target
