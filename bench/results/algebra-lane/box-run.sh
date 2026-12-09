#!/bin/sh
set -eu
export CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/omnigenous-algebra-297
mkdir -p "$CARGO_TARGET_DIR"
OUT="$BOXRUN_WORK/algebra_lane_results.txt"
: > "$OUT"

log_line() {
  printf '%s\n' "$1"
  printf '%s\n' "$1" >> "$OUT"
}

run_logged() {
  if "$@" > "$BOXRUN_WORK/step.log" 2>&1; then
    cat "$BOXRUN_WORK/step.log"
    cat "$BOXRUN_WORK/step.log" >> "$OUT"
  else
    rc=$?
    cat "$BOXRUN_WORK/step.log"
    cat "$BOXRUN_WORK/step.log" >> "$OUT"
    exit "$rc"
  fi
}

log_line "=== ENV ==="
run_logged uname -a
run_logged rustc --version
run_logged cargo --version
run_logged sh -c "lscpu | grep -E 'Model name|CPU\(s\):' | head -n 2"

log_line "=== FMT & CLIPPY ==="
run_logged rustfmt --edition 2021 --check serving/peregrine/examples/algebra_lane_test.rs
run_logged cargo clippy -p peregrine --example algebra_lane_test -- -D warnings

log_line "=== UNIT TESTS (--locked check, fallback if workspace Cargo.lock stale at main) ==="
if cargo test --locked -p peregrine --example algebra_lane_test > "$BOXRUN_WORK/step.log" 2>&1; then
  cat "$BOXRUN_WORK/step.log"
  cat "$BOXRUN_WORK/step.log" >> "$OUT"
  log_line "LOCKED_TEST=PASS"
else
  rc=$?
  cat "$BOXRUN_WORK/step.log"
  cat "$BOXRUN_WORK/step.log" >> "$OUT"
  log_line "LOCKED_TEST=FAIL_EXIT_${rc}_FALLBACK_UNLOCKED"
  run_logged cargo test -p peregrine --example algebra_lane_test
fi

log_line "=== RELEASE BUILD ==="
RUSTFLAGS="-C target-cpu=native" run_logged cargo build --release -p peregrine --example algebra_lane_test

log_line "=== INPUT VERIFICATION ==="
run_logged stat -c '%n %s' /opt/item194/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
run_logged sha256sum /opt/item194/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf

log_line "=== MEASUREMENT RUN: QWEN3.6-35B-A3B + GAUSSIAN CONTROL ==="
run_logged "$CARGO_TARGET_DIR/release/examples/algebra_lane_test" \
  --gguf /opt/item194/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --rep-layers 0,19,39 \
  --sweep-experts 32 \
  --full-natural \
  --gaussian-draws 64

if [ -f /home/ctown-admin/models/nemotron-30b-a3b-q4.nht ]; then
  log_line "=== OPTIONAL CROSS-CHECK: NEMOTRON-30B-A3B (.nht) ==="
  run_logged stat -c '%n %s' /home/ctown-admin/models/nemotron-30b-a3b-q4.nht
  run_logged sha256sum /home/ctown-admin/models/nemotron-30b-a3b-q4.nht
  run_logged "$CARGO_TARGET_DIR/release/examples/algebra_lane_test" \
    --nht /home/ctown-admin/models/nemotron-30b-a3b-q4.nht \
    --gaussian-draws 32
fi

log_line "=== TARGET DIR SIZE ==="
run_logged du -sm "$CARGO_TARGET_DIR"
