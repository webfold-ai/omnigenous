#!/bin/bash
# item523-lease.sh — THE one hard shared lease for every heavy item-523 job on the fallback
# (nervous-system-twn / VM 100). Operately benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y.
#
#   item523-lease.sh <job-id> -- <command ...>
#
# job ids and their caps (one job at a time, always; the lease is the item's existing bench
# lock file, so nothing of this item can run beside anything else of this item):
#
#   job-id         MemAvailable admission / stop floor (MiB)   cores   nice   wall    address-space cap
#   build          12000 / 8000                                   0-5     10     45 m    64 GiB (runaway guard)
#   convert-shard  11500 / 8000                                   0-5     10     30 m    4 GiB (the ingest is streaming)
#   selftest-cpu   13500 / 7500                                   0-7      5     20 m    16 GiB
#   selftest-gpu    9500 / 7500 (+ VRAM free >= artifact+656)   0-7      5     20 m    —
#   bench-cpu      13500 / 7500                                   0-7      5     60 m    16 GiB
#   bench-gpu       9500 / 7500 (+ VRAM free >= artifact+656)   0-7      5     60 m    —
#
# root must be >= 6,200 MiB (the 6,000 floor plus headroom). The floor is sampled every 5 s for
# the whole job; a breach stops ONLY this job's process group (setsid), never by name. Every job
# leaves a JSON record under ~/.cache/item523-models/zaya-native/jobs/. Nothing here touches
# LightOnOCR, swap, daemons or any other tenant.
set -u
umask 077
JOB=${1:-}
if [ -z "$JOB" ] || [ "${2:-}" != "--" ]; then
  echo "usage: item523-lease.sh <build|convert-shard|selftest-cpu|selftest-gpu|bench-cpu|bench-gpu> -- <command ...>" >&2
  exit 64
fi
shift 2
CMD="$*"
ART=${ITEM523_ARTIFACT:-$HOME/.cache/item523-models/zaya-native/artifact/zaya1-8B-67d34da515b30409ee8daa67c3605c4402d03f6f-q4.zq4}
LEASE=$HOME/.cache/item523-models/item523-bench.lock
JOBDIR=$HOME/.cache/item523-models/zaya-native/jobs
mkdir -p "$JOBDIR"
at() { date -u +%FT%TZ; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
space() { df -Pm -- "$1" | awk 'NR==2 {print $4}'; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
ADM=0; FLOOR=0; CORES=""; NICE=0; WALL=""; AS=""; VRAM=0
case "$JOB" in
  build)          ADM=12000; FLOOR=8000; CORES=0-5; NICE=10; WALL=45m; AS=64GiB ;;
  convert-shard)  ADM=11500; FLOOR=8000; CORES=0-5; NICE=10; WALL=30m; AS=4GiB ;;
  selftest-cpu)   ADM=13500; FLOOR=7500; CORES=0-7; NICE=5;  WALL=20m; AS=16GiB ;;
  selftest-gpu)   ADM=9500;  FLOOR=7500; CORES=0-7; NICE=5;  WALL=20m; VRAM=1 ;;
  bench-cpu)      ADM=13500; FLOOR=7500; CORES=0-7; NICE=5;  WALL=60m; AS=16GiB ;;
  bench-gpu)      ADM=9500;  FLOOR=7500; CORES=0-7; NICE=5;  WALL=60m; VRAM=1 ;;
  *) echo "unknown job id '$JOB'" >&2; exit 64 ;;
esac
REC=$JOBDIR/$(date -u +%Y%m%dT%H%M%SZ)-$JOB.json
exec 9>"$LEASE"
if ! flock -n 9; then
  echo "LEASE-BUSY ($JOB): $LEASE is held by another item523 job — one job at a time" >&2
  exit 75
fi
A=$(avail); D=$(space /); V=$(vfree 2>/dev/null || echo 0)
NEED_V=$(( $(stat -c %s -- "$ART" 2>/dev/null || echo 0) / 1048576 + 656 ))
if [ "$A" -lt "$ADM" ] || [ "$D" -lt 6200 ]; then
  echo "ADMISSION-REFUSED ($JOB): MemAvailable $A MiB (need $ADM), root $D MiB (need 6200)" >&2
  exit 73
fi
if [ "$VRAM" = 1 ] && [ "$V" -lt "$NEED_V" ]; then
  echo "ADMISSION-REFUSED ($JOB): VRAM free $V MiB < artifact + 656 = $NEED_V MiB" >&2
  exit 73
fi
printf '{"job":"%s","start":"%s","lease":"%s","admit_mem_mib":%s,"floor_mem_mib":%s,"mem_mib_at_start":%s,"root_mib_at_start":%s,"vram_free_at_start":%s,"cores":"%s","nice":%s,"wall":"%s","as_cap":"%s","command":"%s"\n' \
  "$JOB" "$(at)" "$LEASE" "$ADM" "$FLOOR" "$A" "$D" "$V" "$CORES" "$NICE" "$WALL" "${AS:-none}" "$CMD" > "$REC"
export ITEM523_LEASE=1 ITEM523_JOB=$JOB
echo "== $(at) lease taken by $JOB (mem $A, root $D, vram $V): $CMD"
RLIMIT=()
[ -n "$AS" ] && RLIMIT=(prlimit "--as=$AS")
setsid nice -n "$NICE" taskset -c "$CORES" "${RLIMIT[@]}" timeout --kill-after=15s "$WALL" bash -o pipefail -c "$CMD" &
PID=$!
PGID=$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d ' ')
MIN=$A; STOPPED=0
while kill -0 "$PID" 2>/dev/null; do
  A=$(avail); D=$(space /)
  [ "$A" -lt "$MIN" ] && MIN=$A
  if [ "$A" -lt "$FLOOR" ] || [ "$D" -lt 6000 ]; then
    echo "== $(at) FLOOR-BREACH ($JOB): mem $A MiB (floor $FLOOR) / root $D MiB — stopping this job's process group $PGID only" >&2
    STOPPED=1
    [ -n "$PGID" ] && kill -TERM -- "-$PGID" 2>/dev/null
    sleep 5
    [ -n "$PGID" ] && kill -KILL -- "-$PGID" 2>/dev/null
    break
  fi
  sleep 5
done
wait "$PID" 2>/dev/null
RC=$?
printf ',"end":"%s","rc":%s,"min_mem_mib":%s,"floor_breach":%s,"mem_mib_at_end":%s}\n' "$(at)" "$RC" "$MIN" "$STOPPED" "$(avail)" >> "$REC"
echo "== $(at) lease released: $JOB rc=$RC min_mem_mib=$MIN floor_breach=$STOPPED record=$REC"
exit "$RC"
