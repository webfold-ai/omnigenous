#!/bin/bash
# item523-zaya-build.sh — build the zaya1 example (feature gpu) and the lib-test binary, then run
# the zaya unit controls. Run it THROUGH item523-lease.sh (job id build): nice, -j 3, MemAvailable
# and root floors, process-group-only stops.
# Operately benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
# Environment: ITEM523_SOURCE (the tokenizer directory, required), ITEM523_TARGET (cargo target
# dir, default <checkout>/target), ITEM523_RUN (log dir, default <checkout>/.box/item523-run —
# .box is gitignored), ITEM523_CHECKOUT (default: this script's checkout), ITEM523_SHA (label).
set -u
umask 077
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
SRC=${ITEM523_CHECKOUT:-$ROOT}
RUN=${ITEM523_RUN:-$ROOT/.box/item523-run}
export CARGO_TARGET_DIR=${ITEM523_TARGET:-$ROOT/target}
export RUSTFLAGS="-C target-cpu=haswell" CARGO_INCREMENTAL=0
LOG=${ITEM523_BUILD_LOG:-$RUN/build-$(date -u +%Y%m%dT%H%M%SZ).log}
mkdir -p "$RUN"
exec >>"$LOG" 2>&1
cd "$SRC" || exit 1
echo "start=$(date -u +%FT%TZ) source_sha=${ITEM523_SHA:-unknown} mem_mib=$(awk "/MemAvailable:/ {print int(\$2/1024)}" /proc/meminfo)"
F='^warning: patch\|^  |\|^  =\|^help:\|^      \|^warning: unused\|^   Compiling\|^    Finished\|^warning: `peregrine`\|^$'
nice -n 10 cargo build --release -p peregrine --features gpu --example zaya1 -j 3 2>&1 | grep -v "$F"
rc=${PIPESTATUS[0]}; echo "build-example rc=$rc $(date -u +%FT%TZ)"; [ "$rc" -eq 0 ] || exit "$rc"
nice -n 10 cargo test --release -p peregrine --lib zaya --no-run -j 3 2>&1 | grep -v "$F"
rc=${PIPESTATUS[0]}; echo "build-tests rc=$rc $(date -u +%FT%TZ)"; [ "$rc" -eq 0 ] || exit "$rc"
export ZAYA_TOKENIZER_DIR=${ITEM523_SOURCE:?ITEM523_SOURCE must name the tokenizer directory}
nice -n 10 cargo test --release -p peregrine --lib zaya -j 1 -- --nocapture --test-threads=1 2>&1 | grep -v "$F" | tail -40
echo "tests rc=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
echo "end mem_mib=$(awk "/MemAvailable:/ {print int(\$2/1024)}" /proc/meminfo)"
