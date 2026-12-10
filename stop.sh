#!/usr/bin/env bash
# Stop the local Studio selected by the same options as ./start.sh.
here="$(dirname -- "$(readlink -f -- "$0")")" || exit 1
exec "$here/start.sh" "$@" --stop
