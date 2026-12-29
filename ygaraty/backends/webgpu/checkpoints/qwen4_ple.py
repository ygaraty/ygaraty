"""Backwards-compatible alias for `ygaraty.checkpoints.qwen4_ple`."""

import sys
import ygaraty.checkpoints.qwen4_ple as _target

sys.modules[__name__] = _target
