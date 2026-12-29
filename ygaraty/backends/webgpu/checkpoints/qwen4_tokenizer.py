"""Backwards-compatible alias for `ygaraty.checkpoints.qwen4_tokenizer`."""

import sys
import ygaraty.checkpoints.qwen4_tokenizer as _target

sys.modules[__name__] = _target
