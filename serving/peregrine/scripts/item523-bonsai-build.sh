#!/bin/bash
# item523 — build the native Bonsai 2.5-27B bench (the `bonsai25_bench` example, feature gpu) and
# run the Hadamard loader laws. Run it THROUGH item523-lease.sh (job id build): nice, -j 3,
# MemAvailable and root floors, process-group-only stops.
# Operately benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
# Environment: ITEM523_TARGET (cargo target dir, default <checkout>/target), ITEM523_RUN (log dir,
# default <checkout>/.box/item523-run — .box is gitignored), ITEM523_CHECKOUT (default: this
# checkout), ITEM523_SHA (label), LINT_ONLY=1 (rustfmt --check + clippy -D warnings, no build).
set -u
umask 077
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
SRC=${ITEM523_CHECKOUT:-$ROOT}
RUN=${ITEM523_RUN:-$ROOT/.box/item523-run}
export CARGO_TARGET_DIR=${ITEM523_TARGET:-$ROOT/target}
export RUSTFLAGS="-C target-cpu=haswell" CARGO_INCREMENTAL=0
LOG=${ITEM523_BUILD_LOG:-$RUN/bonsai-build-$(date -u +%Y%m%dT%H%M%SZ).log}
mkdir -p "$RUN"
exec >>"$LOG" 2>&1
cd "$SRC" || exit 1
echo "start=$(date -u +%FT%TZ) source_sha=${ITEM523_SHA:-unknown} mem_mib=$(awk "/MemAvailable:/ {print int(\$2/1024)}" /proc/meminfo)"
F='^warning: patch\|^  |\|^  =\|^help:\|^      \|^warning: unused\|^   Compiling\|^    Finished\|^warning: `peregrine`\|^$'
FILES="serving/peregrine/src/serve/model/hadamard.rs serving/peregrine/src/serve/model/loaders.rs serving/peregrine/src/serve/gguf.rs serving/peregrine/examples/bonsai25_bench.rs serving/peregrine/examples/pq2_perm.rs"
rustfmt --edition 2021 $FILES   # format in place on the box; the worktree pulls the files back
rustfmt --edition 2021 --check $FILES > "$RUN/bonsai-fmt-check.diff" 2>&1
echo "fmt_check_rc=$? lines=$(wc -l < "$RUN/bonsai-fmt-check.diff")"
nice -n 10 cargo clippy --release -p peregrine --features gpu --lib --example bonsai25_bench -j 3 -- -D warnings > "$RUN/bonsai-clippy.txt" 2>&1
echo "clippy_rc=$?"
grep -B3 -A16 "^error" "$RUN/bonsai-clippy.txt" | grep -v "^--$" | cut -c1-200 | head -120
if [ "${LINT_ONLY:-0}" = 1 ]; then echo "lint-only end $(date -u +%FT%TZ)"; exit 0; fi
nice -n 10 cargo build --release -p peregrine --features gpu --example bonsai25_bench --example pq2_perm -j 3 2>&1 | grep -v "$F"
rc=${PIPESTATUS[0]}; echo "build-example rc=$rc $(date -u +%FT%TZ)"; [ "$rc" -eq 0 ] || exit "$rc"
nice -n 10 cargo test --release -p peregrine --lib -j 3 -- --nocapture --test-threads=1 hadamard pq2_0 2>&1 | grep -v "$F" | tail -30
echo "tests rc=${PIPESTATUS[0]} $(date -u +%FT%TZ)"
ls -la -- "$CARGO_TARGET_DIR/release/examples/bonsai25_bench" | cut -c1-120
echo "end mem_mib=$(awk "/MemAvailable:/ {print int(\$2/1024)}" /proc/meminfo)"
