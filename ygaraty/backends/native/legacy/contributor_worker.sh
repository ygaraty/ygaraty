#!/bin/sh
# The parent supplies its installed Python interpreter. Inference requests arrive on stdin.
exec "$1" -m ygaraty.backends.native.legacy.contributor_worker
