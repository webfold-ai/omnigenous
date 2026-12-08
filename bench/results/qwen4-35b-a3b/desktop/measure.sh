#!/bin/bash
# vrampool desktop MEASUREMENT — run ON twn-desktop-liam, after build.sh. v3.
#
# PeeWee's corrections after the 06:38 incident, all baked in here:
#   * SERVEFOLD_MOE_TIER0_BYTES is a PER-LAYER budget: 50 MiB × 40 layers ≈ 2 GiB total,
#     100 MiB × 40 ≈ 4 GiB total. The first run passed 2 GiB, which allowed ALL 10240 experts
#     resident (23.17 GiB) on a 14.9 GB machine — never again.
#   * every run is wrapped in a hard memory limit that KILLS instead of swapping:
#     systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 (verified present; if the
#     user bus refuses the scope, the run aborts — no unbounded fallback).
#   * the watcher reads MemAvailable every 5 s and kills the run under 2 GiB (PeeWee's floor;
#     box-run's 1536 MiB kill floor stays for the build script).
#
# Arms: tier0 ≈ 2 GiB total: pool OFF vs pool ON (default 8 GiB VRAM budget); if memory held,
# repeat at tier0 ≈ 4 GiB total. Per arm x prompt: generation tok/s, the pool's report lines,
# peak RSS (VmHWM), peak GPU memory (nvidia-smi sampling), output text for off-vs-on equality.
#
# v3 additions (the parallel-fetch + fill-first + route-tally slice):
#   * a STALE-BINARY GUARD: the 08 Dec grid ran a binary built before ae243a72 (no tally
#     hook, no fill rule, no clean shutdown) and lost hours to it — the guard refuses.
#   * peak RSS now reads the REAL model process (the old pgrep picked the sudo wrapper's
#     pid and printed 7 MiB on every arm).
#   * the LONG RUN: one 1024-token generation, pool on, the ROUTE TALLY on — the pool
#     reaches steady state and the tally feeds examples/route_oracle's oracle coverage,
#     printed in the summary.
set -uo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"

BIN=$HOME/peewee/factory/qwen4-bin/generate-vrampool
ORACLE=$HOME/peewee/factory/qwen4-bin/route_oracle
MODEL=${VRAMPOL_MODEL:-/srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
OUT=$HOME/peewee/factory/vrampool-results
TOKENS=${VRAMPOL_GEN_TOKENS:-256}
MEMMAX=${VRAMPOL_MEMMAX:-9G}
TIER2G=${VRAMPOL_TIER0_2G:-52428800}    # 50 MiB per layer × 40 layers ≈ 2 GiB resident experts
TIER4G=${VRAMPOL_TIER0_4G:-104857600}   # 100 MiB per layer × 40 layers ≈ 4 GiB resident experts
SKIP_T2OFF=${VRAMPOL_SKIP_T2OFF:-0}     # 1 = the t2-off arm already completed in an earlier run
# Pin the NVIDIA ICD: under sudo root enumerates the 9950X3D's Radeon iGPU first, and the
# pool's vkCreateDevice died VkResult -8 (FEATURE_NOT_PRESENT) on it. Both env spellings for
# loader-version safety. Exported here AND passed through sudo (the ICD lookup happens inside
# root's process).
NVICD=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES="$NVICD" VK_ICD_FILENAMES="$NVICD"
mkdir -p "$OUT"

[ -x "$BIN" ] || { echo "[measure] no binary at $BIN — run build.sh first"; exit 65; }
# THE STALE-BINARY GUARD: the route-tally hook (SERVEFOLD_ROUTE_TALLY_FILE's [moe-tally]
# lines) exists only in the ae243a72-and-later build. A stale binary silently runs the OLD
# path (no parallel fetch, no fill-first rule) and segfaults at exit (the atexit teardown
# the clean shutdown in examples/generate.rs skips) — exactly what the 08 Dec grid ran.
# grep -c, not -q: -q's early exit SIGPIPEs strings and pipefail calls that a failure.
strings -a "$BIN" | grep -c "moe-tally" > /dev/null || {
  echo "[measure] $BIN is STALE (no route-tally hook) — run build.sh, then rerun this"
  exit 66
}
if [ ! -r "$MODEL" ]; then
  echo "[measure] MODEL NOT READABLE: $MODEL — the owner must open the pair first"
  exit 71
fi

prompts=("What is the capital of France?" "def add(a, b):" "Johann Sebastian Bach was born in" "The capital of France is")

avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
swap_used() { awk '/SwapTotal/{t=$2} /SwapFree/{print int((t-$2)/1024)}' /proc/meminfo; }

run_arm() { # <tag> <tier0_per_layer_bytes> <pool 0|1> [tokens] [prompt indexes]
  local tag=$1 tier=$2 pool=$3 i p rc job sampler v rss gpid
  local tokens=${4:-$TOKENS}
  local idxs=${5:-0 1 2 3}
  for i in $idxs; do
    p=${prompts[$i]}
    if [ "$(avail)" -lt 2048 ]; then
      echo "[measure] MemAvailable $(avail) MiB under the 2 GiB floor before arm $tag prompt $i — STOPPING"
      return 75
    fi
    echo "[measure] arm $tag prompt $i (pool=$pool tier0=$tier/layer tokens=$tokens) start $(date -u +%H:%M:%S) avail=$(avail)MiB"

    # the model pair is root-readable: a sudo INSIDE liam's systemd scope — the scope bounds
    # the model process (MemoryMax, zero swap allowance), root only opens the file
    systemd-run --user --scope -p "MemoryMax=$MEMMAX" -p MemorySwapMax=0 \
      sudo -n env HOME=/home/liam VK_DRIVER_FILES="$NVICD" VK_ICD_FILENAMES="$NVICD" \
      SERVEFOLD_MOE_TIERS=1 SERVEFOLD_MOE_TIER0_BYTES="$tier" \
      SERVEFOLD_VRAM_POOL="$pool" SERVEFOLD_VRAM_POOL_REPORT=1024 \
      SERVEFOLD_GEN_TOKENS=$tokens SERVEFOLD_MEM=1 SERVEFOLD_ROUTE_TALLY_FILE=$OUT/tally-$tag-$i.txt \
      "$BIN" "$MODEL" "$p" q4 \
      > "$OUT/$tag.out.$i.log" 2> "$OUT/$tag.err.$i.log" &
    job=$!
    sleep 2
    # the REAL model process: its argv starts with the binary path — the sudo wrapper's
    # starts with /usr/bin/sudo, which is how the v2 sampler ended up reading the wrapper
    gpid=$(pgrep -f "^$BIN " | head -1)
    # the GPU sampler: peak device memory for this run's lifetime
    (
      while kill -0 "$job" 2>/dev/null; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || break
        sleep 5
      done
    ) > "$OUT/$tag.gpu.$i.log" &
    sampler=$!
    # the watcher: MemAvailable every 5 s, kill under 2 GiB (PeeWee's floor)
    (
      while kill -0 "$job" 2>/dev/null; do
        a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
        if [ "${a:-0}" -lt 2048 ]; then
          echo "[measure] WATCHDOG: MemAvailable ${a:-0} MiB under 2048 — killing arm $tag prompt $i"
          sudo -n pkill -KILL -f "generate-vrampool"
          kill -KILL "$job" 2>/dev/null
          exit 0
        fi
        sleep 5
      done
    ) > "$OUT/$tag.watch.$i.log" &
    watch=$!
    # peak RSS from VmHWM of the real model process, no GNU time dependency
    rss=0
    while kill -0 "$job" 2>/dev/null; do
      if [ -n "$gpid" ] && [ -r "/proc/$gpid/status" ]; then
        v=$(awk '/VmHWM/{print int($2)}' "/proc/$gpid/status" 2>/dev/null)
        [ -n "$v" ] && [ "$v" -gt "$rss" ] && rss=$v
      fi
      sleep 5
    done
    wait "$job"
    rc=$?
    kill "$sampler" "$watch" 2>/dev/null
    echo "$rss" > "$OUT/$tag.rss.$i.log"
    local gpu_max
    gpu_max=$(sort -n "$OUT/$tag.gpu.$i.log" 2>/dev/null | tail -1)
    [ -n "$gpu_max" ] || gpu_max=NA
    echo "[measure] arm $tag prompt $i rc=$rc peak_rss=$((rss/1024))MiB gpu_max=${gpu_max}MiB swap_used=$(swap_used)MiB avail_after=$(avail)MiB"
    if [ "$rc" -eq 99 ]; then
      echo "[measure] the systemd scope refused — NOT running unbounded; stop"
      return 99
    fi
    if [ "$rc" -eq 139 ] && grep -q "\[speed\]" "$OUT/$tag.out.$i.log"; then
      # the OLD teardown segfault: the run completed and the process died in the Vulkan
      # atexit afterwards. The clean shutdown in examples/generate.rs (_exit after flush)
      # should make this unreachable — if it fires on the new binary, the crash is NOT the
      # atexit and needs a fresh look.
      echo "[measure] arm $tag prompt $i: exit-time segfault AFTER completion — the arm's data is complete, continuing"
      continue
    fi
    [ "$rc" -eq 0 ] || { echo "[measure] arm $tag prompt $i FAILED — see $OUT/$tag.err.$i.log (tail:)"; tail -3 "$OUT/$tag.err.$i.log" | sed 's/^/    /'; return "$rc"; }
  done
  return 0
}

arm_memory_ok() { # <tag>: peak RSS under 9 GiB (the scope's own bound) and swap near zero
  local tag=$1 f peak=0 v
  for f in "$OUT/$tag.rss."*.log; do
    [ -e "$f" ] || continue
    v=$(cat "$f")
    [ -n "$v" ] && [ "$v" -gt "$peak" ] && peak=$v
  done
  echo "[measure] $tag peak RSS across prompts: $((peak/1024)) MiB"
  [ "$peak" -lt 9437184 ]   # 9 GiB in KiB — the scope should have killed above this anyway
}

echo "[measure] model: $MODEL · tokens per run: $TOKENS · MemoryMax=$MEMMAX · GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
systemd-run --user true 2>/dev/null || { echo "[measure] systemd-run --user refused — the hard limit is not available, NOT running"; exit 98; }

if [ "$SKIP_T2OFF" = "1" ]; then
  echo "[measure] VRAMPOL_SKIP_T2OFF=1 — the t2-off arm is already complete in $OUT"
else
  run_arm t2-off "$TIER2G" 0 || exit 75
fi
SKIP_T2ON=${VRAMPOL_SKIP_T2ON:-0}
if [ "$SKIP_T2ON" = "1" ]; then
  echo "[measure] VRAMPOL_SKIP_T2ON=1 — the t2-on arm is already complete in $OUT"
else
  run_arm t2-on "$TIER2G" 1 || exit 75
fi
SKIP_T4OFF=${VRAMPOL_SKIP_T4OFF:-0}
if [ "$SKIP_T4OFF" = "1" ]; then
  echo "[measure] VRAMPOL_SKIP_T4OFF=1 — the t4-off arm is already complete in $OUT"
else
  run_arm t4-off "$TIER4G" 0 || exit 75
fi
run_arm t4-on "$TIER4G" 1 || exit 75

# THE LONG RUN: ONE 1024-token generation, pool on, the ROUTE TALLY on (prompt 0 only —
# the 256-token arms above already carry the off-vs-on equality). The pool reaches steady
# state; tally-long-0.txt feeds the oracle coverage in the summary.
SKIP_LONG=${VRAMPOL_SKIP_LONG:-0}
LONG_TOKENS=${VRAMPOL_LONG_TOKENS:-1024}
if [ "$SKIP_LONG" = "1" ]; then
  echo "[measure] VRAMPOL_SKIP_LONG=1 — the 1024-token run is already complete in $OUT"
else
  run_arm long "$TIER2G" 1 "$LONG_TOKENS" 0 || exit 75
fi

# ── the report: tok/s, pool lines, tier bill, and the token equality ──────────
echo "==================== SUMMARY ===================="
for tag in t2-off t2-on t4-off t4-on long; do
  ls "$OUT/$tag.out."*.log >/dev/null 2>&1 || continue
  echo "---- $tag"
  for f in "$OUT/$tag.out."*.log; do
    echo "  $(basename "$f"): $(grep -h '\[speed\]' "$f")"
  done
  for f in "$OUT/$tag.err."*.log; do
    grep -h "vram-pool" "$f" 2>/dev/null | tail -1 | sed 's/^/  /'
  done
  for f in "$OUT/$tag.out."*.log; do
    grep -h "\[tiers\]" "$f" | sed 's/^/  /'
    grep -hE "total resident|peak RSS" "$f" | sed 's/^/  /'
  done
done
echo "---- token equality (off vs on):"
for i in 0 1 2 3; do
  for tier in t2 t4; do
    if [ -f "$OUT/$tier-off.out.$i.log" ] && [ -f "$OUT/$tier-on.out.$i.log" ]; then
      if diff -q <(grep -h '\[text\]' "$OUT/$tier-off.out.$i.log") \
                 <(grep -h '\[text\]' "$OUT/$tier-on.out.$i.log") >/dev/null; then
        echo "  $tier prompt $i: tokens IDENTICAL"
      else
        echo "  $tier prompt $i: tokens DIFFER — see $OUT/$tier-{off,on}.out.$i.log"
      fi
    fi
  done
done
echo "---- oracle coverage (the long run's tally, examples/route_oracle):"
if [ -f "$OUT/tally-long-0.txt" ] && [ -x "$ORACLE" ]; then
  "$ORACLE" "$OUT/tally-long-0.txt" | sed 's/^/  /'
else
  echo "  (no $OUT/tally-long-0.txt or no route_oracle binary — build.sh builds it)"
fi
echo "[measure] done $(date -u +%H:%M:%S) — logs in $OUT"
