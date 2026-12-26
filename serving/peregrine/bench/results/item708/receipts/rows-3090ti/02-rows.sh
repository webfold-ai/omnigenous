#!/bin/bash
# item 708 on the desktop host (the RTX 3090 Ti): THE ROWS - the device chain with the routed
# experts ON the device (B: SERVEFOLD_VRAM_POOL=1, the batch path) and on the host (C:
# SERVEFOLD_EXPERT_BATCH=0), through SERVEFOLD_MOE_TIERS (this host has 14.9 GB of RAM: the
# experts stay on disk beyond a 4 GB host tier, and the pool admits them from the tier), beside
# llama.cpp (the item 710 lane b13171 CUDA build streamed from the box) on the same file and prompts. Every
# device pass is ONE hold on the shared lease <desktop-home>/gpu.lock (flock -w 900, never forced,
# the fd closed for children, 1,800 s cap, a 1,800 s gap after) behind the 12,000 MiB
# MemAvailable gate and a VRAM-free reading. Run with nohup; poll logs/rows-<ts>/summary.log.
set -u
W=<desktop-home>/item708-rows
export M=$W/logs/rows-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$M"
export BIN=<desktop-home>/item708-bin/qwen4_e3a_bench
export GGUF=<desktop-home>/item708-models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
LB=<desktop-home>/item708-llama/build/bin/llama-cli
LOCK=<desktop-home>/gpu.lock
STATE=$W/.lease.released
export ITEM578_SWAP_FLOOR_MIB=${ITEM578_SWAP_FLOOR_MIB:-0} ITEM578_FLOOR_MIB=${ITEM578_FLOOR_MIB:-4000}
unset SERVEFOLD_CHUNKED_PREFILL SERVEFOLD_GPU_PREFILL SERVEFOLD_MOE_TIERS PREFILL_MATCH_DECODE SERVEFOLD_VRAM_POOL SERVEFOLD_VRAM_POOL_BYTES SERVEFOLD_VRAM_POOL_REPORT SERVEFOLD_EXPERT_BATCH
. "$W/rows-lib.sh"
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
# lease708-desktop.sh <job> -- <cmd ...>: the shared lease, the 12,000 MiB gate, the VRAM floor
# (VRAM_FLOOR MiB free, default 14000 for a pool row), the 1,800 s cap, the 1,800 s gap
lease() {
  local name=$1; shift; [ "${1:-}" = "--" ] && shift
  local floor=${VRAM_FLOOR:-14000}
  if [ -f "$STATE" ]; then
    local last; last=$(tr -dc '0-9' < "$STATE"); last=${last:-0}
    local w=$(( last + 1800 - $(date +%s) )); [ "$w" -gt 0 ] && { echo "$(at) hand-off: ${w}s must pass after this lane's last release ($name)"; sleep "$w"; }
  fi
  exec 9>"$LOCK"
  flock -w 900 9 || { echo "$(at) NOT RUN ($name): the shared lease is held after a 900 s wait - not forced"; return 75; }
  local A V; A=$(avail); V=$(vfree)
  echo "$(at) lease taken ($name): MemAvailable ${A} MiB (gate 12000), vram free ${V} MiB (floor $floor), load $(cut -d' ' -f1-3 /proc/loadavg), beside: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
  if [ "$A" -lt 12000 ] || [ "$V" -lt "$floor" ]; then
    echo "$(at) ADMISSION-REFUSED ($name): MemAvailable ${A} MiB (gate 12000), vram free ${V} MiB (floor $floor)"
    flock -u 9; date +%s > "$STATE"; return 73
  fi
  timeout 1800 "$@" 9>&-; local rc=$?
  flock -u 9; date +%s > "$STATE"
  echo "$(at) lease released ($name): job rc=$rc"
  return $rc
}
{
echo "== $(at) rows on the desktop (the RTX 3090 Ti) at $(git -C <desktop-home>/item708-omnigenous rev-parse --short HEAD); bench $(sha256sum "$BIN" | cut -c1-16) ($(du -m "$BIN" | cut -f1) MB); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1); llama.cpp $( [ -x "$LB" ] && echo "$(sha256sum "$LB" | cut -c1-16) $($LB --version 2>/dev/null | head -1)" || echo "absent at $LB")"
echo "-- the pair, as the SHA256SUMS names it:"; (cd "$(dirname "$GGUF")" && sha256sum Qwen4-35B-A3B-UD-Q4_K_M-0000*-of-00002.gguf | cut -c1-16,65-)
export SERVEFOLD_GPU=1
# hold 1: B and C at 32 (three arms, the quality column, the prompt pin file), B's 2K seq row
lease "rows1: B/C 32 + B 2K" -- bash "$W/desktop-09a-rows1.sh"
# the HOST chain (no device, no lease): 32
export SERVEFOLD_MOE_TIERS=100000000 SERVEFOLD_MOE_TIER0_BYTES=0 SERVEFOLD_GPU=0 SERVEFOLD_VRAM_POOL=0 SERVEFOLD_EXPERT_BATCH=0
bench HOST-32 32 128 4096 seq arithmetic
unset SERVEFOLD_GPU SERVEFOLD_VRAM_POOL SERVEFOLD_EXPERT_BATCH
export SERVEFOLD_GPU=1
lease "rows2: C 2K + B 2K x2" -- bash "$W/desktop-09b-rows2.sh"
lease "rows3: B 8K" -- bash "$W/desktop-09c-rows3.sh"
lease "rows4: llama.cpp 2K + 8K" -- bash "$W/desktop-09d-llama.sh"
echo "== $(at) rows done"
} 2>&1 | tee "$M/summary.log"
