"""Backwards-compatible alias for `ygaraty.backends.native.legacy.client`."""

import sys

import ygaraty.backends.native.legacy.client as _target

sys.modules[__name__] = _target
