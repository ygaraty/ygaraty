"""Backwards-compatible alias for `ygaraty.serving.chat_slots`."""

import sys
import ygaraty.serving.chat_slots as _target

sys.modules[__name__] = _target
