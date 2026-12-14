#!/bin/bash
# item523 — native ZAYA1-8B Q4 conversion on the authorized fallback (nervous-system-twn).
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523, owner correction e13665).
#
# Source: the pinned official BF16 shards 67d34da515b30409ee8daa67c3605c4402d03f6f. Every shard is
# STREAMED through the converter on stdin — shards 1 and 4 are the item's own verified files on
# disk (cat), shards 2 and 3 come straight from the pinned URL — so no shard is ever staged on
# disk or in tmpfs. The converter hashes each stream as it passes, verifies the pinned sha256
# BEFORE committing the shard, reads whole-layer windows of <= 512 MiB, and streams the 1.07 GB
# embedding row chunk by row chunk. The artifact (~5.05 GiB) is written under the item's own cache
# on the box root disk (page-cache backed, mmap'd by every reader); the 6,000 MiB root floor is
# kept. The checkpoint disk carries only receipts (it has ~5 GB free).
#
# Guards: one item523 job at a time (the existing bench lock); MemAvailable >= 7,500 MiB and
# root >= 6,000 MiB before every step AND sampled every 5 s while a step runs (breach = stop).
# No swap, no privilege, no daemon; LightOnOCR untouched.
set -u
umask 077
REV=67d34da515b30409ee8daa67c3605c4402d03f6f
SRC=$HOME/.cache/item523-models/zaya-bf16-r1/checkpoint
RUN=$HOME/factory/item523-zaya-run
OUTDIR=$HOME/.cache/item523-models/zaya-native/artifact
OUT=$OUTDIR/zaya1-8B-$REV-q4.zq4
BIN=${BIN:-$HOME/factory/item523-zaya-target/release/examples/zaya1}
SRCREV=${SRCREV:-UNKNOWN}
URL=https://huggingface.co/Zyphra/ZAYA1-8B/resolve/$REV
NAMES=(model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors model-00004-of-00004.safetensors)
mkdir -p "$OUTDIR" "$RUN"
LOG=$RUN/convert.log
if [ -z "${ITEM523_LEASE:-}" ]; then exec 9>"$HOME/.cache/item523-models/item523-bench.lock"; fi
if [ -z "${ITEM523_LEASE:-}" ]; then flock -n 9 || { echo "another item523 bench holds the lock"; exit 75; }; fi
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
space() { df -Pm -- "$1" | awk 'NR==2 {print $4}'; }
state() { echo "$(at) mem_mib=$(avail) root_mib=$(space /) artifact_dir_mib=$(space "$OUTDIR") load=$(cut -d' ' -f1-3 /proc/loadavg)"; }
guard() {
  local a d; a=$(avail); d=$(space /)
  if [ "$a" -lt 7500 ] || [ "$d" -lt 6000 ]; then echo "$(at) GUARD-STOP mem=$a root=$d"; exit 70; fi
}
# run a shell command under a 5 s sampler that stops it on a breach
step() {
  local name=$1 cmd=$2
  guard
  echo "== $(at) $name"
  bash -o pipefail -c "$cmd" & local p=$!
  local min=999999 a d
  while kill -0 "$p" 2>/dev/null; do
    a=$(avail); d=$(space /)
    [ "$a" -lt "$min" ] && min=$a
    if [ "$a" -lt 7500 ] || [ "$d" -lt 6000 ]; then
      echo "$(at) RESOURCE-SAFETY-STOP mem=$a root=$d — killing $name"
      pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null; sleep 3; kill -KILL "$p" 2>/dev/null
      break
    fi
    sleep 5
  done
  wait "$p"; local rc=$?
  echo "== $(at) $name rc=$rc min_mem_mib=$min"
  return $rc
}
CURL="curl --proto =https --proto-redir =https --fail --silent --show-error --location --connect-timeout 12 --max-time 1500 --speed-limit 262144 --speed-time 90"
echo "##### $(at) convert start: $(state)"
[ -x "$BIN" ] || { echo "no binary at $BIN"; exit 66; }
# ITEM523_RESTART=1: the previous partial artifact and its state are this item's own disposable
# scratch; drop them and start the container over (a converted shard is never resumed across a
# converter change).
if [ "${ITEM523_RESTART:-0}" = 1 ] && [ -e "$OUT" ]; then
  echo "$(at) restart: removing the previous partial $(stat -c %s -- "$OUT") bytes and its state"
  rm -f -- "$OUT" "$OUT.state.json"
fi
if [ ! -f "$OUT" ]; then
  step "convert start" "'$BIN' convert start --src '$SRC' --out '$OUT' --source-rev '$SRCREV'" || exit $?
fi
for i in 0 1 2 3; do
  n=${NAMES[$i]}
  if [ -f "$SRC/$n" ]; then
    producer="cat '$SRC/$n'"
  else
    producer="$CURL '$URL/$n'"
  fi
  ok=0
  for attempt in 1 2 3; do
    L0=$(wc -l < "$LOG")
    if step "convert shard $((i+1))/4 ($n, stream, attempt $attempt)" \
        "$producer | '$BIN' convert shard --src '$SRC' --out '$OUT' --shard $i --stream"; then
      ok=1; break
    fi
    # a refusal is deterministic (layout, name, shape, hash): retrying cannot change it
    if tail -n +"$((L0 + 1))" "$LOG" | grep -q -E "refusing|not a ZAYA1 tensor|layout check failed|unsupported layout|expected|interleave|over MAX_WINDOW|is not the pinned|the pin is"; then
      echo "$(at) shard $((i+1)): deterministic refusal on attempt $attempt — not retrying"
      break
    fi
    echo "$(at) shard $((i+1)) attempt $attempt failed on the stream/download; the converter discarded any partial region"
    sleep 5
  done
  [ $ok -eq 1 ] || { echo "$(at) shard $((i+1)) could not be converted"; exit 72; }
done
step "convert finish" "'$BIN' convert finish --src '$SRC' --out '$OUT'" || exit $?
step "artifact sha256" "sha256sum -- '$OUT'"
step "verify" "'$BIN' verify '$OUT'"
step "info" "'$BIN' info '$OUT'"
echo "##### $(at) convert done: $(state)"
ls -la -- "$OUT"*
