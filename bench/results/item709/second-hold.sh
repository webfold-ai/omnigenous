#!/bin/bash
# item 709: the second lease hold on the 3060 box - the device fold's parity test and the
# after rows, on the same file and prompts as the before rows. Run ON the box.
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
df -m / | tail -1
exec 9>"$LOCK"
if ! flock -w 900 9; then
  echo "NOT-RUN: the item lease was not free within 900 s"
  exit 75
fi
echo "== lease acquired $(date -u +%FT%TZ)"

echo "== 1. the device fold parity test (the built test binary, run directly)"
TESTBIN=$(ls -t $CARGO_TARGET_DIR/release/deps/peregrine-* | grep -v '\.d$' | head -1)
"$TESTBIN" --ignored --nocapture the_device_fold_is_the_host_fold \
  > "$OUT/fold-parity2-$stamp.log" 2>&1
echo "   exit $? ($TESTBIN)"

echo "== 2. the after device rows (fold on device)"
"$NEW/bonsai25_device" "$GGUF" --bench --repeat 1 --ctx 256 --n 32 \
  > "$OUT/device-rows-fold-$stamp.jsonl" 2> "$OUT/device-rows-fold-$stamp.err"
echo "   exit $?"

echo "== 3. the after Engine rows (fold on device)"
SERVEFOLD_GPU=1 "$NEW/bonsai25_bench" "$GGUF" as-stored 256 32 4096 \
  > "$OUT/engine-rows-fold-$stamp.jsonl" 2> "$OUT/engine-rows-fold-$stamp.err"
echo "   exit $?"

echo "== 4. the first-token agreement against the CPU as-stored reference"
"$NEW/bonsai25_device" "$GGUF" --vs-cpu 6 --limits 1,4,64 \
  > "$OUT/vs-cpu-fold-$stamp.jsonl" 2> "$OUT/vs-cpu-fold-$stamp.err"
echo "   exit $?"

9>&-
flock -u 9
echo "== lease released $(date -u +%FT%TZ)"
