"""Backwards-compatible alias for `ygaraty.compiler.legacy_packed.packed_stage`."""

import sys
import ygaraty.compiler.legacy_packed.packed_stage as _target

sys.modules[__name__] = _target
