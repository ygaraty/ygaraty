"""Backwards-compatible alias for `ygaraty.serving.contributor_tls`."""

import sys

if __name__ == "__main__":
    from pathlib import Path

    _repo = str(Path(__file__).resolve().parents[3])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)
    from ygaraty.serving.contributor_tls import invitation_pin

    try:
        print(invitation_pin(sys.argv[1]))
    except (ValueError, IndexError) as error:
        sys.exit(str(error))
else:
    import ygaraty.serving.contributor_tls as _target

    sys.modules[__name__] = _target
