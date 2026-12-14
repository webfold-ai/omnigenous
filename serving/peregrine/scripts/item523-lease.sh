#!/bin/bash
# item523-lease.sh — THE one hard shared lease for every heavy job of this slice on the
# benchmark host. Operately benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
#
#   item523-lease.sh <job-id> -- <command ...>
#
# job ids and their caps (one job at a time, always; the lease is one lock file, so nothing of
# this item can run beside anything else of this item):
#
#   job-id         MemAvailable admission / stop floor (MiB)   cores   nice   wall
#   build          12000 / 8000                                   0-5     10     45 m
#   convert-shard  11500 / 8000                                   0-5     10     30 m
#   selftest-cpu   13500 / 7500                                   0-7      5     20 m
#   selftest-gpu    9500 / 7500 (+ VRAM free >= artifact + 656)  0-7      5     20 m
#   bench-cpu      13500 / 7500                                   0-7      5     60 m
#   bench-gpu       9500 / 7500 (+ VRAM free >= artifact + 656)  0-7      5     60 m
#   serve           9500 / 7500 (+ VRAM free >= artifact + 656)  0-7      5     30 m
#
# The RAM figures follow from the artifact's residency: the packed file is ~5.05 GiB wherever it
# is mapped, the CPU row face is a second ~5.05 GiB (so *-cpu jobs need 7,500 + 5,050 + headroom),
# the device face is not. A device job is refused unless free VRAM covers the charts plus the
# staging window plus a margin. root must stay >= 6,200 MiB. The floor is sampled every 5 s for
# the whole job; a breach stops ONLY this job's process group (setsid), never by name. Every job
# leaves a JSON record under $ITEM523_WORK/zaya-native/jobs/.
#
# Every path comes from the environment — nothing here assumes a layout outside the checkout:
#   ITEM523_WORK    required: a private work directory (the lease lock, job records, receipts)
#   ITEM523_ARTIFACT optional: the packed container (for the VRAM fit check)
set -u
umask 077
JOB=${1:-}
if [ -z "$JOB" ] || [ "${2:-}" != "--" ]; then
  echo "usage: item523-lease.sh <build|convert-shard|selftest-cpu|selftest-gpu|bench-cpu|bench-gpu|serve> -- <command ...>" >&2
  exit 64
fi
shift 2
CMD="$*"
if [ -z "${ITEM523_WORK:-}" ]; then
  echo "ITEM523_WORK must name the private work directory" >&2
  exit 64
fi
WORK=$ITEM523_WORK
ART=${ITEM523_ARTIFACT:-$WORK/zaya-native/artifact/zaya1-8B-67d34da515b30409ee8daa67c3605c4402d03f6f-q4.zq4}
LEASE=$WORK/item523-bench.lock
JOBDIR=$WORK/zaya-native/jobs
mkdir -p "$JOBDIR"
at() { date -u +%FT%TZ; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
space() { df -Pm -- "$1" | awk 'NR==2 {print $4}'; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
ADM=0; FLOOR=0; CORES=""; NICE=0; WALL=""; VRAM=0
case "$JOB" in
  build)          ADM=12000; FLOOR=8000; CORES=0-5; NICE=10; WALL=45m ;;
  convert-shard)  ADM=11500; FLOOR=8000; CORES=0-5; NICE=10; WALL=30m ;;
  selftest-cpu)   ADM=13500; FLOOR=7500; CORES=0-7; NICE=5;  WALL=20m ;;
  selftest-gpu)   ADM=9500;  FLOOR=7500; CORES=0-7; NICE=5;  WALL=20m; VRAM=1 ;;
  bench-cpu)      ADM=13500; FLOOR=7500; CORES=0-7; NICE=5;  WALL=60m ;;
  bench-gpu)      ADM=9500;  FLOOR=7500; CORES=0-7; NICE=5;  WALL=60m; VRAM=1 ;;
  serve)          ADM=9500;  FLOOR=7500; CORES=0-7; NICE=5;  WALL=30m; VRAM=1 ;;
  *) echo "unknown job id '$JOB'" >&2; exit 64 ;;
esac
REC=$JOBDIR/$(date -u +%Y%m%dT%H%M%SZ)-$JOB.json
exec 9>"$LEASE"
if ! flock -n 9; then
  echo "LEASE-BUSY ($JOB): the lease is held by another item523 job — one job at a time" >&2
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
printf '{"job":"%s","start":"%s","admit_mem_mib":%s,"floor_mem_mib":%s,"mem_mib_at_start":%s,"root_mib_at_start":%s,"vram_free_at_start":%s,"cores":"%s","nice":%s,"wall":"%s","command":"%s"\n' \
  "$JOB" "$(at)" "$ADM" "$FLOOR" "$A" "$D" "$V" "$CORES" "$NICE" "$WALL" "$CMD" > "$REC"
export ITEM523_LEASE=1 ITEM523_JOB=$JOB
echo "== $(at) lease taken by $JOB (mem $A, root $D, vram $V): $CMD"
# No address-space rlimit: 'prlimit --as=64GiB bash -c "echo"' segfaulted bash 5.2 on the
# benchmark host (2026-12-14), so the floor sampler below is the only guard.
setsid nice -n "$NICE" taskset -c "$CORES" timeout --kill-after=15s "$WALL" bash -o pipefail -c "$CMD" &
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
