"""Backwards-compatible alias for `ygaraty.backends.native.engines.muse_dflash2`."""

import sys
import ygaraty.backends.native.engines.muse_dflash2 as _target

sys.modules[__name__] = _target
