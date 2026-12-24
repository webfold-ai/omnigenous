#!/bin/bash
# item 708 lane: run a pass under lease708.sh, retrying while the shared item lease is busy
# (rc 75, the item 709 lane's holds run beside this lane's): never forced, a pause between tries.
# Usage: lease708-retry.sh <name> -- <command ...>
set -u
W=<lane>
NAME=${1:?}; shift; [ "${1:-}" = "--" ] || { echo "usage"; exit 64; }; shift
for try in $(seq 1 40); do
  bash "$W/lease708.sh" "$NAME" -- "$@"; rc=$?
  [ $rc = 75 ] || exit $rc
  echo "$(date -u +%FT%TZ) lease busy (try $try): pausing 180 s"
  sleep 180
done
echo "$(date -u +%FT%TZ) gave up: the lease stayed busy"
exit 75
