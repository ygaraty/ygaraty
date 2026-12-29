"""Backwards-compatible alias for `ygaraty.serving.models_cache`."""

import sys
import ygaraty.serving.models_cache as _target

sys.modules[__name__] = _target
