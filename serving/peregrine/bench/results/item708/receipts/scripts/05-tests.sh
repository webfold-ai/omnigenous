#!/bin/bash
# item 708 lane: build the gpu-feature lib test binary into tmpfs, run the named tests under the
# item lease, then delete the target. Usage: 05-tests.sh <filter> [--ignored] [--exact]
#   e.g. 05-tests.sh serve::gpu_chunk::tests
#        05-tests.sh serve::gpu_chunk::tests::batched_device_experts_pin_the_host_fold --ignored --exact
set -u
W=<lane>
cd "$W/omnigenous" || exit 66
export PEREGRINE_GGUF_FIXTURES=<fixtures>
export GIT_CONFIG_GLOBAL=/dev/null CARGO_NET_GIT_FETCH_WITH_CLI=true RUSTFLAGS="-C target-cpu=haswell" CARGO_INCREMENTAL=0
export CARGO_TARGET_DIR=<shm>/target
F=${1:?filter}; shift
mkdir -p "$CARGO_TARGET_DIR" "$W/logs" "$W/work"
T=$CARGO_TARGET_DIR/debug/deps/peregrine-*
if [ -z "$(ls $T 2>/dev/null | grep -v '\.d$')" ] || [ "${REBUILD:-0}" = 1 ]; then
  echo "== $(date -u +%FT%TZ) build lib tests (gpu) at $(git rev-parse --short HEAD); shm free $(df -Pm /dev/shm | awk 'NR==2{print $4}') MB, root $(df -Pm / | awk 'NR==2{print $4}') MB, load $(cut -d' ' -f1-3 /proc/loadavg)"
  nice -n 10 cargo test -p peregrine --features gpu --lib --no-run -j 4 > "$W/logs/build-tests.log" 2>&1; rc=$?
  echo "== $(date -u +%FT%TZ) build rc=$rc; target $(du -sm "$CARGO_TARGET_DIR" | cut -f1) MB; shm free $(df -Pm /dev/shm | awk 'NR==2{print $4}') MB"
  [ $rc = 0 ] || { grep -n -A 12 "^error" "$W/logs/build-tests.log" | head -80; git checkout -- Cargo.lock 2>/dev/null; exit $rc; }
  git checkout -- Cargo.lock 2>/dev/null
fi
BIN=$(ls -t $T | grep -v '\.d$' | head -1)
echo "test binary: $BIN ($(du -m "$BIN" | cut -f1) MB) sha256 $(sha256sum "$BIN" | cut -c1-16)"
LOG="$W/logs/test-$(echo "$F" | tr ':/' '__')$( [ "${1:-}" = --ignored ] && echo -ignored ).log"
echo "== $(date -u +%FT%TZ) run $F $* at $(git rev-parse --short HEAD)" | tee "$LOG"
bash "$W/lease708.sh" "tests $F" -- env SERVEFOLD_VRAM_POOL_REPORT=0 "$BIN" "$F" "$@" --test-threads=1 --nocapture >> "$LOG" 2>&1
rc=$?
echo "rc=$rc" >> "$LOG"
grep -E "^test |test result|rc=|\[chunk-pin\]|\[vram-pool\] (refused|device|layer)|lease|ADMISSION|NOT RUN|panicked" "$LOG" | cut -c1-220 | head -60
exit $rc
