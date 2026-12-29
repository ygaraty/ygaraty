"""Backwards-compatible alias for `ygaraty.compiler.planners.gguf_planner`."""

import sys
import ygaraty.compiler.planners.gguf_planner as _target

sys.modules[__name__] = _target
