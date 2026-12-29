"""Backwards-compatible alias for `ygaraty.serving.model_artifacts`."""

import sys
import ygaraty.serving.model_artifacts as _target

sys.modules[__name__] = _target
