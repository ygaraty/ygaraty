"""Backwards-compatible alias for `ygaraty.compiler.legacy_packed.packed_matvec`."""

import sys
import ygaraty.compiler.legacy_packed.packed_matvec as _target

sys.modules[__name__] = _target
