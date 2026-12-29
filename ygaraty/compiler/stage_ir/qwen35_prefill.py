"""Backwards-compatible alias for `ygaraty.compiler.stage_ir.prefill_pass`."""

import sys
import ygaraty.compiler.stage_ir.prefill_pass as _target

sys.modules[__name__] = _target
