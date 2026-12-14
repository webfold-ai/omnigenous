#!/bin/bash
# item523 — native ZAYA1-8B Q4 selftest + benchmark on the benchmark host.
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523, owner correction e13665).
#
#   item523-zaya-bench.sh gpu|cpu [repeats=3] [ctx=256,2048] [max_new=128]
#
# One job at a time (the item lease), a fresh device-fit read before a device load (free VRAM
# >= artifact + staging + margin — a file size alone does not establish fit), RAM floors, 1 s
# VRAM/temperature and 2 s MemAvailable samplers for the whole run, an optional extra lock before
# the timed rows. Receipts (JSONL + samplers + host facts) land in $ITEM523_WORK/zaya-native and,
# when ITEM523_DURABLE names one, a durable directory. Greedy, one slot, thinking off, no
# speculation, no prompt reuse; nothing is left running.
#
# Environment: ITEM523_WORK (required), ITEM523_BIN (optional), ITEM523_SOURCE (the tokenizer
# directory, required), ITEM523_RUN (optional logs), ITEM523_DURABLE (optional), ITEM523_EXTRA_LOCK
# (optional lock file to wait on).
set -u
umask 077
REV=67d34da515b30409ee8daa67c3605c4402d03f6f
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the checkpoint (tokenizer) directory}"
OUT=$ITEM523_WORK/zaya-native/artifact/zaya1-8B-$REV-q4.zq4
BIN=${ITEM523_BIN:-$ITEM523_WORK/target/release/examples/zaya1}
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
RECEIPTS=$ITEM523_WORK/zaya-native
DURABLE=${ITEM523_DURABLE:-}
TOK=$ITEM523_SOURCE
MODE=${1:-gpu}; REPEATS=${2:-3}; CTX=${3:-256,2048}; MAXNEW=${4:-128}
mkdir -p "$RECEIPTS" "$RUN"
if [ -z "${ITEM523_LEASE:-}" ]; then exec 9>"$ITEM523_WORK/item523-bench.lock"; fi
if [ -z "${ITEM523_LEASE:-}" ]; then flock -n 9 || { echo "another item523 bench holds the lock"; exit 75; }; fi
TAG=$RUN/bench-$MODE-$(date -u +%Y%m%dT%H%M%SZ)
LOG=$TAG.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
space() { df -Pm -- "$1" | awk 'NR==2 {print $4}'; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
ART=$(stat -c %s -- "$OUT" 2>/dev/null || echo 0)
NEED=$(( ART / 1048576 + 256 + 400 ))
echo "##### $(at) bench $MODE start: mem_mib=$(avail) root_mib=$(space /) vram_free_mib=$(vfree) artifact_bytes=$ART"
[ -x "$BIN" ] || { echo "no binary at $BIN"; exit 66; }
[ "$ART" -gt 0 ] || { echo "no artifact at $OUT"; exit 66; }
if [ "$MODE" = gpu ]; then
  if [ "$(vfree)" -lt "$NEED" ]; then
    echo "GPU-FIT-REFUSED: free $(vfree) MiB < needed ~$NEED MiB (artifact + 256 staging + 400 margin)"; exit 73
  fi
  [ "$(avail)" -ge 9000 ] || { echo "MEM-REFUSED $(avail) MiB"; exit 73; }
else
  # the CPU face is a second resident copy of the chart beside the artifact's pages
  [ "$(avail)" -ge $(( ART / 1048576 + 7600 )) ] || { echo "MEM-REFUSED for the cpu face: $(avail) MiB"; exit 73; }
fi
( while true; do echo "$(at) $(nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu,power.draw,clocks.current.sm,clocks_throttle_reasons.active --format=csv,noheader)"; sleep 1; done ) > "$TAG.vram" & SP1=$!
( while true; do echo "$(at) mem_mib=$(avail) root_mib=$(space /) load=$(cut -d' ' -f1 /proc/loadavg)"; sleep 2; done ) > "$TAG.mem" & SP2=$!
{ uptime; echo; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; echo; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; echo; "$BIN" info "$OUT"; } > "$TAG.host" 2>&1
export ZAYA_TOKENIZER_DIR=$TOK
cleanup() {
  kill $SP1 $SP2 2>/dev/null; wait $SP1 $SP2 2>/dev/null
  cp -- "$TAG".* "$RECEIPTS/" 2>/dev/null
  if [ -n "$DURABLE" ] && mkdir -p "$DURABLE" 2>/dev/null; then cp -- "$TAG".* "$DURABLE/" 2>/dev/null; rm -f -- "$DURABLE"/*.ref; fi
  echo "##### $(at) end: receipts $RECEIPTS/$(basename "$TAG").*${DURABLE:+ (copied to $DURABLE)}"
}
trap cleanup EXIT
if [ "$MODE" = gpu ]; then
  echo "== $(at) selftest cpu (reference)"; nice -n 5 "$BIN" selftest "$OUT" --ref "$TAG.ref" > "$TAG.selftest-cpu.jsonl" 2> "$TAG.selftest-cpu.err"; echo "rc=$?"
  echo "== $(at) selftest gpu (vs the saved reference)"; nice -n 5 "$BIN" selftest "$OUT" --gpu --ref "$TAG.ref" > "$TAG.selftest-gpu.jsonl" 2> "$TAG.selftest-gpu.err"; echo "rc=$?"
  rm -f -- "$TAG.ref"
else
  echo "== $(at) selftest cpu"; nice -n 5 "$BIN" selftest "$OUT" > "$TAG.selftest-cpu.jsonl" 2> "$TAG.selftest-cpu.err"; echo "rc=$?"
fi
cat "$TAG".selftest-*.jsonl
if [ -n "${ITEM523_EXTRA_LOCK:-}" ]; then
  echo "== $(at) waiting for the extra lock"
  flock -w 1200 "$ITEM523_EXTRA_LOCK" true || echo "LOCK-TIMEOUT (continuing under the item lease only)"
fi
echo "== $(at) bench rows: repeats=$REPEATS ctx=$CTX max_new=$MAXNEW (mem_mib=$(avail) vram_free_mib=$(vfree))"
nice -n 5 "$BIN" bench "$OUT" --backend "$MODE" --repeats "$REPEATS" --ctx "$CTX" --max-new "$MAXNEW" > "$TAG.jsonl" 2> "$TAG.err"
echo "bench rc=$? $(at)"
tail -3 "$TAG.err"
