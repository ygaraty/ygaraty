"""Backwards-compatible alias for `ygaraty.backends.native.engines.muse_launch`."""

import sys
import ygaraty.backends.native.engines.muse_launch as _target

sys.modules[__name__] = _target
