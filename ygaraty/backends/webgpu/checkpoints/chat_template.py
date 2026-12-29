"""Backwards-compatible alias for `ygaraty.checkpoints.chat_template`."""

import sys
import ygaraty.checkpoints.chat_template as _target

sys.modules[__name__] = _target
