"""Backwards-compatible alias for `ygaraty.compiler.stage_ir.arena`."""

import sys
import ygaraty.compiler.stage_ir.arena as _target

sys.modules[__name__] = _target
