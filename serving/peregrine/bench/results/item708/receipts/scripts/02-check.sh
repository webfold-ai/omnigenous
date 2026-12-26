#!/bin/bash
# item 708 lane: the gpu-feature check of the serving crate at the merged tree, into tmpfs.
# Usage: 02-check.sh [lib|tests]  - tests also builds the lib test binary (--no-run).
set -u
W=<lane>
cd "$W/omnigenous" || exit 66
export PEREGRINE_GGUF_FIXTURES=<fixtures>
export GIT_CONFIG_GLOBAL=/dev/null CARGO_NET_GIT_FETCH_WITH_CLI=true RUSTFLAGS="-C target-cpu=haswell" CARGO_INCREMENTAL=0
export CARGO_TARGET_DIR=<shm>/target
mkdir -p "$CARGO_TARGET_DIR" "$W/logs"
echo "== $(date -u +%FT%TZ) check at $(git rev-parse --short HEAD) ($(git status --short | wc -l) uncommitted paths); shm free $(df -Pm /dev/shm | awk 'NR==2{print $4}') MB, root $(df -Pm / | awk 'NR==2{print $4}') MB, load $(cut -d' ' -f1-3 /proc/loadavg)"
if [ "${1:-lib}" = tests ]; then
  nice -n 10 cargo test -p peregrine --features gpu --lib --no-run -j 4 > "$W/logs/check.log" 2>&1
else
  nice -n 10 cargo check -p peregrine --features gpu --lib -j 4 > "$W/logs/check.log" 2>&1
fi
rc=$?
echo "== $(date -u +%FT%TZ) rc=$rc; target $(du -sm "$CARGO_TARGET_DIR" | cut -f1) MB; shm free $(df -Pm /dev/shm | awk 'NR==2{print $4}') MB"
grep -E "^(error|warning)" "$W/logs/check.log" | sort | uniq -c | sort -rn | head -12
grep -n -A 12 "^error" "$W/logs/check.log" | head -120
exit $rc
