"""Validate headless invitations; trust only the pin in the supplied share link.

This file also runs directly from the packaged shell launcher, without imports
from Ygaraty or optional dependencies. Never discover trust from the network.
"""

import base64
import binascii
import sys
from urllib.parse import parse_qs, urlsplit


def invitation_pin(value):
    url = urlsplit(value)
    if (url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.password is not None
            or any(c.isspace() or ord(c) < 32 for c in value)):
        raise ValueError("Invalid contributor URL")
    url.port  # Reject malformed ports before passing the URL to another parser.
    fragment = parse_qs(url.fragment, keep_blank_values=True)
    keys = fragment.get("key", [])
    if len(keys) != 1 or not keys[0] or any(ord(c) < 32 or ord(c) == 127 for c in keys[0]):
        raise ValueError("Expected one contributor key")
    pins = fragment.get("tls-spki")
    if pins is None:
        return ""
    if url.scheme != "https" or len(pins) != 1:
        raise ValueError("Expected one TLS fingerprint on an HTTPS link")
    pin = pins[0]
    try:
        decoded = base64.b64decode(pin, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Invalid TLS fingerprint; copy a new link from launch") from error
    if len(decoded) != 32 or base64.b64encode(decoded).decode("ascii") != pin:
        raise ValueError("Invalid TLS fingerprint; copy a new link from launch")
    return pin


if __name__ == "__main__":
    try:
        print(invitation_pin(sys.argv[1]))
    except (ValueError, IndexError) as error:
        sys.exit(str(error))
