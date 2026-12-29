"""Backwards-compatible alias for `ygaraty.serving.model_registry`."""

import sys
import ygaraty.serving.model_registry as _target

sys.modules[__name__] = _target
