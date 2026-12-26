#!/bin/bash
# item 709: the coopmat PQ2 GEMM hold on the 3060 box - the chunk-32 A/B (the cooperative-matrix
# kernel against the DP4A batch over DM32), the Engine A/B at 2K, and the chunk's first-token
# agreement against the CPU reference. Run ON the box.
set -u
# every path comes from the environment (no host, login or path is written here):
#   GGUF=<the verified Bonsai checkpoint> BIN=<release examples dir> OUT=<run output dir>
#   LOCK=<the item lease lock> CARGO_HOME=<cargo home> CARGO_TARGET_DIR=<target dir>
: "${GGUF:?the verified Bonsai GGUF}"
: "${BIN:?the release examples dir}"
: "${OUT:?the run output dir}"
: "${LOCK:?the item lease lock}"
: "${CARGO_HOME:?the cargo home}"
: "${CARGO_TARGET_DIR:?the cargo target dir}"
export CARGO_HOME CARGO_TARGET_DIR
export RUSTFLAGS="-C target-cpu=haswell"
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
  echo "NOT-RUN: the item lease was not free within 900 s"
  exit 75
fi
echo "== lease acquired $(date -u +%FT%TZ)"
for dial in 1 0; do
  echo "== DeviceChain chunk 32, coopmat dial $dial"
  SERVEFOLD_BONSAI_COOPMAT=$dial "$BIN/bonsai25_device" "$GGUF" --bench --repeat 1 \
    --chunk 32 --ctx 256,2048 --n 32 \
    > "$OUT/coopmat-dev-chunk32-$dial-$stamp.jsonl" 2> "$OUT/coopmat-dev-chunk32-$dial-$stamp.err"
  echo "   exit $?"
  echo "== Engine chunk 32, coopmat dial $dial, 2K"
  SERVEFOLD_GPU=1 SERVEFOLD_CHUNKED_PREFILL=32 SERVEFOLD_BONSAI_COOPMAT=$dial \
    "$BIN/bonsai25_bench" "$GGUF" as-stored 2048 32 4096 \
    > "$OUT/coopmat-engine-chunk32-$dial-$stamp.jsonl" 2> "$OUT/coopmat-engine-chunk32-$dial-$stamp.err"
  echo "   exit $?"
done
echo "== the chunk's first-token agreement against the CPU reference"
"$BIN/bonsai25_device" "$GGUF" --chunk 32 --vs-cpu 6 --limits 1,4,64 \
  > "$OUT/coopmat-vs-cpu-$stamp.jsonl" 2> "$OUT/coopmat-vs-cpu-$stamp.err"
echo "   exit $?"
9>&-
flock -u 9
echo "== lease released $(date -u +%FT%TZ)"
