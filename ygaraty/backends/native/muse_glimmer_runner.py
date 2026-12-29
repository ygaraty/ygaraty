"""Backwards-compatible alias for `ygaraty.backends.native.engines.muse_glimmer_runner`."""

import sys
import ygaraty.backends.native.engines.muse_glimmer_runner as _target

sys.modules[__name__] = _target
