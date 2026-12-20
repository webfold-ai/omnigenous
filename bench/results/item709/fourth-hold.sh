#!/bin/bash
# item 709: the fourth lease hold - the LONG-generation paired A/B (n=128, one load per run),
# host fold against device fold, alternating, so a minute-scale load swing cannot pick the arm.
# Run ON the box.
set -u
export CARGO_HOME=$HOME/item709-cargo
export CARGO_TARGET_DIR=$HOME/item709-target
export RUSTFLAGS="-C target-cpu=haswell"
GGUF=/mnt/item523-checkpoint/data/verified-item523/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
NEW=$HOME/item709-target/release/examples
OUT=$HOME/item709-runs
LOCK=/home/ctown-admin/.cache/item523-models/item523-bench.lock
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "== host readings $stamp"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
free -m | head -2
exec 9>"$LOCK"
if ! flock -w 900 9; then
  echo "NOT-RUN: the item lease was not free within 900 s"
  exit 75
fi
echo "== lease acquired $(date -u +%FT%TZ)"
run() {
  local arm=$1 rep=$2
  if [ "$arm" = host ]; then
    SERVEFOLD_BONSAI_HOST_FOLD=1 "$NEW/bonsai25_device" "$GGUF" --bench --repeat 1 --ctx 0 --n 128 \
      > "$OUT/ab2-$arm-$rep-$stamp.jsonl" 2> "$OUT/ab2-$arm-$rep-$stamp.err"
  else
    "$NEW/bonsai25_device" "$GGUF" --bench --repeat 1 --ctx 0 --n 128 \
      > "$OUT/ab2-$arm-$rep-$stamp.jsonl" 2> "$OUT/ab2-$arm-$rep-$stamp.err"
  fi
  echo "   $arm $rep exit $?"
}
run host 1; run dev 1
run dev 2; run host 2
9>&-
flock -u 9
echo "== lease released $(date -u +%FT%TZ)"
