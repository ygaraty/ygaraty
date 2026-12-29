"""Backwards-compatible alias for `ygaraty.compiler.stage_ir.kernel_registry`."""

import sys
import ygaraty.compiler.stage_ir.kernel_registry as _target

sys.modules[__name__] = _target
