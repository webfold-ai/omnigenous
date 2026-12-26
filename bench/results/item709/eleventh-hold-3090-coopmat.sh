#!/bin/bash
# item 709: the coopmat PQ2 GEMM hold on the 3090 Ti host - the chunk-32 A/B (the
# cooperative-matrix kernel against the DP4A batch over DM32) and the Engine A/B at 2K.
# Run ON the 3090 Ti host. The Prism reference is the item 688 record's, not re-run here.
set -u
# every path comes from the environment (no host, login or path is written here):
#   GGUF=<the verified Bonsai checkpoint> BIN=<release examples dir> OUT=<run output dir>
#   LOCK=<the host lease lock>
: "${GGUF:?the verified Bonsai GGUF}"
: "${BIN:?the release examples dir}"
: "${OUT:?the run output dir}"
: "${LOCK:?the host lease lock}"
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
9>&-
flock -u 9
echo "== lease released $(date -u +%FT%TZ)"
