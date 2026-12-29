"""Backwards-compatible alias for `ygaraty.compiler.stage_ir.qwen35_prefill`."""

import sys
import ygaraty.compiler.stage_ir.qwen35_prefill as _target

sys.modules[__name__] = _target
