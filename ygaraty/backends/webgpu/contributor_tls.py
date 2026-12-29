"""Backwards-compatible alias for `ygaraty.serving.contributor_tls`."""

import sys
import ygaraty.serving.contributor_tls as _target

sys.modules[__name__] = _target
