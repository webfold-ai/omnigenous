#!/bin/bash
# item 708 lane: the device lease wrapper - ONE hold per pass on the item 523 bench lock:
# a 900 s wait (never forced), the admission gates read AFTER the take (MemAvailable at GATE_MIB,
# root at ROOT_FLOOR - 8,000 MB by default; the device passes run at the e3a runner's own 6,200 MiB
# floor and write logs only), every child with the lock fd closed (9>&-), the hold capped at
# 1,800 s, 1,800 s lease-free after each pass (this lane's own state file). A refused admission
# or a busy lease is recorded and exits non-zero; nothing is worked around.
#   lease708.sh <job-name> -- <command ...>            the wrapper holds the lock
#   lease708.sh --handoff-only <job-name> -- <cmd ...>  the command takes the lock itself (the
#                                                      e3a runner does, flock -n): the wrapper
#                                                      only sleeps the window, reads the
#                                                      admission and caps the hold
set -u
LOCK=<home>/.cache/item523-models/item523-bench.lock
STATE=<lane>/.lease.released
GATE_MIB=${GATE_MIB:-42000}
ROOT_FLOOR=${ROOT_FLOOR:-8000}
HOLD=1
if [ "${1:-}" = "--handoff-only" ]; then HOLD=0; shift; fi
NAME=${1:?job name}; [ "${2:-}" = "--" ] || { echo "usage: lease708.sh [--handoff-only] <job> -- <cmd>"; exit 64; }; shift 2
at() { date -u +%FT%TZ; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
now=$(date +%s)
if [ -f "$STATE" ]; then
  last=$(tr -dc '0-9' < "$STATE" 2>/dev/null); last=${last:-0}
  w=$(( last + 1800 - now ))
  if [ "$w" -gt 0 ]; then echo "$(at) hand-off: ${w}s must pass after this lane's last release"; sleep "$w"; fi
fi
if [ "$HOLD" = 1 ]; then
  exec 9>"$LOCK"
  if ! flock -w 900 9; then
    echo "$(at) NOT RUN ($NAME): the lease is held after a 900 s wait - not forced"
    exit 75
  fi
fi
A=$(avail); D=$(df -Pm / | awk 'NR==2 {print $4}'); V=$(vfree)
echo "$(at) $( [ "$HOLD" = 1 ] && echo 'lease taken' || echo 'hand-off passed, the command takes the lock' ) ($NAME): MemAvailable ${A} MiB, root ${D} MB, vram free ${V:-?} MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
if [ "$A" -lt "$GATE_MIB" ] || [ "$D" -lt "$ROOT_FLOOR" ]; then
  echo "$(at) ADMISSION-REFUSED ($NAME): MemAvailable ${A} MiB (gate ${GATE_MIB}), root ${D} MB (floor ${ROOT_FLOOR})"
  [ "$HOLD" = 1 ] && flock -u 9
  date +%s > "$STATE"; exit 73
fi
cleanup() {
  for p in $(jobs -p); do kill "$p" 2>/dev/null; done
  [ "$HOLD" = 1 ] && flock -u 9 2>/dev/null
  date +%s > "$STATE"
  echo "$(at) lease released ($NAME)"
}
trap cleanup EXIT
timeout 1800 "$@" 9>&-
rc=$?
echo "$(at) job ($NAME) rc=$rc"
exit $rc
