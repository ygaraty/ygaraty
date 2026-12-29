"""Backwards-compatible alias for `ygaraty.compiler.legacy_packed.vulkan_library`."""

import sys
import ygaraty.compiler.legacy_packed.vulkan_library as _target

sys.modules[__name__] = _target
