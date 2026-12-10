#!/usr/bin/env bash
# Start the local Studio. --stop and --kill use the same settings as ./stop.sh.
here="$(dirname -- "$(readlink -f -- "$0")")" || exit 1
exec python3 "$here/server.py" --start "$@"
