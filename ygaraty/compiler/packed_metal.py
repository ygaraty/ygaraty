"""Backwards-compatible alias for `ygaraty.compiler.legacy_packed.packed_metal`."""

import sys
import ygaraty.compiler.legacy_packed.packed_metal as _target

sys.modules[__name__] = _target
