#!/bin/bash
# item 709: the 3090 Ti rows, one lease hold. The Prism reference is the item 688 record's
# (its binary is on that host and is not re-run here). Run ON the 3090 Ti host.
set -u
export PATH=$HOME/.cargo/bin:$PATH
GGUF=$HOME/item688-models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
BIN=$HOME/item709-omnigenous/target/release/examples
OUT=$HOME/item709-runs
LOCK=$HOME/item709-gpu.lock
stamp=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
echo "== host readings $stamp"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
free -m | head -2
df -m / | tail -1
echo "== the artifact"
sha256sum "$GGUF" | cut -c1-16
exec 9>"$LOCK"
if ! flock -w 900 9; then
  echo "NOT-RUN: the host lease was not free within 900 s"
  exit 75
fi
echo "== lease acquired $(date -u +%FT%TZ)"
echo "== 1. the stage table"
"$BIN/bonsai25_device" "$GGUF" --profile > "$OUT/device-profile-$stamp.jsonl" 2> "$OUT/device-profile-$stamp.err"
echo "   exit $?"
echo "== 2. the rows: the scored prompts and the 256/2048 prompts"
"$BIN/bonsai25_device" "$GGUF" --bench --repeat 1 --ctx 256,2048 --n 32 > "$OUT/device-rows-$stamp.jsonl" 2> "$OUT/device-rows-$stamp.err"
echo "   exit $?"
echo "== 3. the Engine rows, the 2K prompt"
SERVEFOLD_GPU=1 "$BIN/bonsai25_bench" "$GGUF" as-stored 2048 32 4096 > "$OUT/engine-rows-$stamp.jsonl" 2> "$OUT/engine-rows-$stamp.err"
echo "   exit $?"
9>&-
flock -u 9
echo "== lease released $(date -u +%FT%TZ)"
