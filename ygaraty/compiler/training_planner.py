"""Backwards-compatible alias for `ygaraty.compiler.planners.training_planner`."""

import sys
import ygaraty.compiler.planners.training_planner as _target

sys.modules[__name__] = _target
