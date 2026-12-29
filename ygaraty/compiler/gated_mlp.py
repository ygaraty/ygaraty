"""Backwards-compatible alias for `ygaraty.compiler.legacy_packed.gated_mlp`."""

import sys
import ygaraty.compiler.legacy_packed.gated_mlp as _target

sys.modules[__name__] = _target
