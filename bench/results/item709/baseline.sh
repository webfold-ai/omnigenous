#!/bin/bash
# item 709 baseline: the current Bonsai step and prefill on the 3060 box, under the item lease.
# Run ON the box from the synced checkout:  bash bench/results/item709/baseline.sh [outdir]
set -u
GGUF=/mnt/item523-checkpoint/data/verified-item523/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
BIN=$HOME/item709-target/release/examples
OUT=${1:-$HOME/item709-runs}
mkdir -p "$OUT"
LOCK=/home/ctown-admin/.cache/item523-models/item523-bench.lock
stamp=$(date -u +%Y%m%dT%H%M%SZ)

echo "== host readings $stamp"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
free -m | head -2
df -m / | tail -1

lease() { exec 9>"$LOCK"; flock -w 900 9; }

# ── 1. one profiled device step: the per-stage device table and the host fold ──────
lease || { echo "NOT-RUN: the item lease was not free within 900 s"; exit 75; }
echo "== lease 1 (profile) $(date -u +%FT%TZ)"
"$BIN/bonsai25_device" "$GGUF" --profile > "$OUT/device-profile-$stamp.jsonl" 2> "$OUT/device-profile-$stamp.err"
echo "profile exit $?"
9>&-; flock -u 9
echo "== lease 1 released $(date -u +%FT%TZ)"
# the time-share ruling: 1,800 s lease-free after every hold, for the lanes that share the box
sleep 1800

# ── 2. the rows: the scored prompts and the ~256 fixture, prefill and decode ───────
lease || { echo "NOT-RUN: the item lease was not free within 900 s"; exit 75; }
echo "== lease 2 (device rows) $(date -u +%FT%TZ)"
"$BIN/bonsai25_device" "$GGUF" --bench --repeat 1 --ctx 256 --n 32 > "$OUT/device-rows-$stamp.jsonl" 2> "$OUT/device-rows-$stamp.err"
echo "device rows exit $?"
9>&-; flock -u 9
echo "== lease 2 released $(date -u +%FT%TZ)"
sleep 1800

# ── 3. the Engine path: the same file through the serving Engine, prefill and decode ─
lease || { echo "NOT-RUN: the item lease was not free within 900 s"; exit 75; }
echo "== lease 3 (Engine rows) $(date -u +%FT%TZ)"
SERVEFOLD_GPU=1 "$BIN/bonsai25_bench" "$GGUF" as-stored 256 32 4096 > "$OUT/engine-rows-$stamp.jsonl" 2> "$OUT/engine-rows-$stamp.err"
echo "engine rows exit $?"
9>&-; flock -u 9
echo "== lease 3 released $(date -u +%FT%TZ)"
