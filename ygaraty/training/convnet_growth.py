"""Backwards-compatible alias for `ygaraty.training.experimental.convnet_growth`."""

import sys
import ygaraty.training.experimental.convnet_growth as _target

sys.modules[__name__] = _target
