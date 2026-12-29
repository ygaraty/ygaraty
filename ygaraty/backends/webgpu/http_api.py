"""Backwards-compatible alias for `ygaraty.serving.http_api`."""

import sys
import ygaraty.serving.http_api as _target

sys.modules[__name__] = _target
