#!/bin/bash
# item 708 lane: rustfmt on the touched files, clippy on the serving lib (gpu), the release bench
# build, the binary copied out, the tmpfs release target cleared. One binary at a time: run after
# the test binary's target is deleted (08-clean-target.sh). Usage: 07-build-bench.sh
set -u
W=<lane>
cd "$W/omnigenous" || exit 66
export GIT_CONFIG_GLOBAL=/dev/null CARGO_NET_GIT_FETCH_WITH_CLI=true RUSTFLAGS="-C target-cpu=haswell" CARGO_INCREMENTAL=0
export PEREGRINE_GGUF_FIXTURES=<fixtures>
export CARGO_TARGET_DIR=<shm>/target-rel
mkdir -p "$CARGO_TARGET_DIR" "$W/bin" "$W/logs"
H=$(git rev-parse --short HEAD)
echo "== $(date -u +%FT%TZ) build bench at $H; shm free $(df -Pm /dev/shm | awk 'NR==2{print $4}') MB; root $(df -Pm / | awk 'NR==2{print $4}') MB"
rustfmt --check --edition 2021 serving/peregrine/src/serve/gpu_pool.rs serving/peregrine/src/serve/gpu_chunk.rs serving/peregrine/src/serve/gpu_chunk_tests.rs > "$W/logs/fmt-touched.txt" 2>&1; echo "rustfmt (touched) rc=$? diffs=$(grep -c '^Diff in' "$W/logs/fmt-touched.txt")"
nice -n 10 cargo clippy -p peregrine --features gpu --lib --target-dir "$CARGO_TARGET_DIR" -j 4 -- -D warnings -A clippy::too_many_arguments > "$W/logs/clippy-lib.log" 2>&1; echo "clippy lib rc=$? ($(grep -c '^error' "$W/logs/clippy-lib.log") error lines, $(grep -c '^warning' "$W/logs/clippy-lib.log") warning lines)"
grep -E "^(error|warning)" "$W/logs/clippy-lib.log" | sort | uniq -c | sort -rn | head -8
nice -n 10 cargo build --release -j 4 --features gpu --target-dir "$CARGO_TARGET_DIR" --example qwen4_e3a_bench > "$W/logs/build-release-bench.log" 2>&1; echo "release bench build rc=$?"
rustfmt --check --edition 2021 serving/peregrine/examples/qwen4_e3a_bench.rs > "$W/logs/fmt-bench.txt" 2>&1; echo "rustfmt bench rc=$? lines=$(wc -l < "$W/logs/fmt-bench.txt")"
nice -n 10 cargo clippy -p peregrine --features gpu --examples --target-dir "$CARGO_TARGET_DIR" -j 4 -- -D warnings -A clippy::too_many_arguments > "$W/logs/clippy-examples.log" 2>&1; echo "clippy examples rc=$?"
git checkout -- Cargo.lock 2>/dev/null
cp "$CARGO_TARGET_DIR/release/examples/qwen4_e3a_bench" "$W/bin/qwen4_e3a_bench" && echo "bench $(sha256sum "$W/bin/qwen4_e3a_bench" | cut -c1-16) at $H ($(du -m "$W/bin/qwen4_e3a_bench" | cut -f1) MB)"
find "$CARGO_TARGET_DIR" -mindepth 1 -delete 2>/dev/null; rmdir "$CARGO_TARGET_DIR" 2>/dev/null
echo "== $(date -u +%FT%TZ) done; shm free $(df -Pm /dev/shm | awk 'NR==2{print $4}') MB"
