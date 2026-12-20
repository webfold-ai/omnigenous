#!/bin/bash
# item 709: the fifth lease hold - the counts: the gpu-feature lib suite once (which carries
# qwen4_load_tests and the Bonsai device tests), then the ignored Bonsai device parity on the
# official file. Run ON the box.
set -u
export CARGO_HOME=$HOME/item709-cargo
export CARGO_TARGET_DIR=$HOME/item709-target
export RUSTFLAGS="-C target-cpu=haswell"
export PEREGRINE_GGUF_FIXTURES=$HOME/factory/peewee-models/fixtures
GGUF=/mnt/item523-checkpoint/data/verified-item523/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
export BONSAI_GGUF=$GGUF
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
cd "$HOME/item709-omnigenous" || exit 66

echo "== 1. the gpu-feature lib suite"
timeout 1200 cargo test --offline -p peregrine --lib --features gpu \
  > "$OUT/lib-suite-$stamp.log" 2>&1
echo "   exit $?"
grep -E "^test result:" "$OUT/lib-suite-$stamp.log" | tail -3

echo "== 2. the ignored Bonsai device parity on the official file"
timeout 400 cargo test --offline -p peregrine --lib --features gpu -- \
  --ignored device_parity_on_the_official_file \
  > "$OUT/device-parity-$stamp.log" 2>&1
echo "   exit $?"
grep -E "^test result:|device_parity" "$OUT/device-parity-$stamp.log" | tail -3

9>&-
flock -u 9
echo "== lease released $(date -u +%FT%TZ)"
