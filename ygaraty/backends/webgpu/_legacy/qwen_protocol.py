"""Backwards-compatible alias for `ygaraty.serving.qwen_protocol`."""

import sys
import ygaraty.serving.qwen_protocol as _target

sys.modules[__name__] = _target
