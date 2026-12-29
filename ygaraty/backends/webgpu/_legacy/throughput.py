"""Backwards-compatible alias for `ygaraty.serving.throughput`."""

import sys
import ygaraty.serving.throughput as _target

sys.modules[__name__] = _target
