"""Backwards-compatible alias for `ygaraty.serving.contributor_roster`."""

import sys
import ygaraty.serving.contributor_roster as _target

sys.modules[__name__] = _target
