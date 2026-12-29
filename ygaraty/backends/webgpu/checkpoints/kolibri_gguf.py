"""Backwards-compatible alias for `ygaraty.checkpoints.kolibri_gguf`."""

import sys
import ygaraty.checkpoints.kolibri_gguf as _target

sys.modules[__name__] = _target
