"""Backwards-compatible alias for `ygaraty.serving.split_run`."""

import sys
import ygaraty.serving.split_run as _target

sys.modules[__name__] = _target
