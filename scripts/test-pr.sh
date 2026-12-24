#!/bin/sh
# Keep the public PID for exact signal and exit status reporting.
exec python3 -E -S "$(dirname "$0")/test_pr_owner.py" "$@"
