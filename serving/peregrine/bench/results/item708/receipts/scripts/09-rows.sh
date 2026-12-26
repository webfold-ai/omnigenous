#!/bin/bash
# item 708 lane: THE ROWS on the 3060 - the driver. Four lease holds (B/C 32 + B 2K; C 2K + B 2K x2;
# B 8K; llama.cpp 2K + 8K) with the host-chain runs (no device, no lease) between holds one and
# two. Run with nohup; poll logs/rows-<ts>/summary.log.
set -u
W=<lane>
export M=$W/logs/rows-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$M"
export BIN=$W/bin/qwen4_e3a_bench GGUF=<cache>/item578-e3a/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export ITEM578_SWAP_FLOOR_MIB=${ITEM578_SWAP_FLOOR_MIB:-0}
unset SERVEFOLD_CHUNKED_PREFILL SERVEFOLD_GPU_PREFILL SERVEFOLD_MOE_TIERS PREFILL_MATCH_DECODE SERVEFOLD_VRAM_POOL SERVEFOLD_VRAM_POOL_BYTES SERVEFOLD_VRAM_POOL_REPORT SERVEFOLD_EXPERT_BATCH
. "$W/rows-lib.sh"
{
echo "== $(at) rows at $(git -C "$W/omnigenous" rev-parse --short HEAD); bench $(sha256sum "$BIN" | cut -c1-16) ($(du -m "$BIN" | cut -f1) MB); root $(df -Pm / | awk 'NR==2{print $4}') MB; MemAvailable $(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo) MiB"
echo "-- the pair, as the SHA256SUMS names it:"; (cd "$(dirname "$GGUF")" && cut -c1-16,65- SHA256SUMS)
bash "$W/lease708-retry.sh" "rows1: B/C 32 + B 2K" -- bash "$W/09a-rows1.sh"
# the HOST chain: no device, no lease
export SERVEFOLD_GPU=0 SERVEFOLD_VRAM_POOL=0 SERVEFOLD_EXPERT_BATCH=0
bench HOST-32 32 128 4096 seq arithmetic --nll
bench HOST-2k 2048 128 4096 seq arithmetic
unset SERVEFOLD_GPU SERVEFOLD_VRAM_POOL SERVEFOLD_EXPERT_BATCH
bash "$W/lease708-retry.sh" "rows2: C 2K + B 2K x2" -- bash "$W/09b-rows2.sh"
bash "$W/lease708-retry.sh" "rows3: B 8K" -- bash "$W/09c-rows3.sh"
bash "$W/lease708-retry.sh" "rows4: llama.cpp 2K + 8K" -- bash "$W/09d-llama.sh"
echo "== $(at) rows done"
} 2>&1 | tee "$M/summary.log"
