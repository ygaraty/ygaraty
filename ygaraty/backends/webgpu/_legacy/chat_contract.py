"""Backwards-compatible alias for `ygaraty.serving.chat_contract`."""

import sys
import ygaraty.serving.chat_contract as _target

sys.modules[__name__] = _target
