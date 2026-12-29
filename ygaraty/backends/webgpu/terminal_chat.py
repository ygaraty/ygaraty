"""Backwards-compatible alias for `ygaraty.serving.terminal_chat`."""

import sys
import ygaraty.serving.terminal_chat as _target

sys.modules[__name__] = _target
