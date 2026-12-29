"""Backwards-compatible alias for `ygaraty.compiler.stage_ir.tape_inference`."""

import sys
import ygaraty.compiler.stage_ir.tape_inference as _target

sys.modules[__name__] = _target
