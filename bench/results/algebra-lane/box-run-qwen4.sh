#!/bin/sh
# The algebra lane test on Qwen4-35B-A3B (arch qwen4exp), the DISTINCT model.
#
# This is box-run.sh's exact gate sequence and measurement flags, with the model
# swapped to Qwen4-35B-A3B and three hard guards against the one mistake the owner
# ruled out (2026-12-09): never substitute or test Qwen3.6-35B-A3B for Qwen4.
#
#   BOXRUN_WORK=/home/ctown-admin/factory/omnigenous-algebra-lane-test \
#     MODEL_DIR=/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m ./bench/results/algebra-lane/box-run-qwen4.sh
#
# /mnt/rammodel is the 40 GiB tmpfs on the build box (10.0.63.10); the model lives in its
# qwen4-35b-a3b-ud-q4_k_m/ subdirectory: Qwen4-35B-A3B UD-Q4_K_M (23.66 GB) + the
# PLE/Engram table (11.52 GB).
set -eu
export CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/omnigenous-algebra-297-qwen4
mkdir -p "$CARGO_TARGET_DIR"

: "${BOXRUN_WORK:?set BOXRUN_WORK to the worktree directory on the box}"
MODEL_DIR="${MODEL_DIR:-/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m}"

# ── resolve the main split, then refuse anything that is not Qwen4 ──────────────
MODEL_MAIN="${MODEL_MAIN:-}"
if [ -z "$MODEL_MAIN" ]; then
  for f in "$MODEL_DIR"/*.gguf; do
    [ -e "$f" ] || continue
    case "$f" in
      *00002-of-*) continue ;;
    esac
    MODEL_MAIN="$f"
    break
  done
fi
[ -n "$MODEL_MAIN" ] || { echo "REFUSING: no GGUF under $MODEL_DIR" >&2; exit 2; }
case "$MODEL_MAIN" in
  *Qwen3*|*qwen3*)
    echo "REFUSING: $MODEL_MAIN is Qwen3.x. This lane measures Qwen4-35B-A3B, a distinct model." >&2
    exit 64
    ;;
  *Qwen4*|*qwen4*)
    : ;;
  *)
    echo "REFUSING: $MODEL_MAIN does not name Qwen4-35B-A3B." >&2
    exit 64
    ;;
esac

OUT="$BOXRUN_WORK/algebra_lane_results_qwen4.txt"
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

log_line "=== MODEL IDENTITY (Qwen4-35B-A3B; never Qwen3.6) ==="
log_line "MODEL_MAIN=$MODEL_MAIN"
log_line "MODEL_DIR=$MODEL_DIR"
run_logged sh -c "df -h '$MODEL_DIR' | tail -n 1"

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

log_line "=== INPUT VERIFICATION (sha256 of every split) ==="
for f in "$MODEL_DIR"/*.gguf; do
  [ -e "$f" ] || continue
  run_logged stat -c '%n %s' "$f"
  run_logged sha256sum "$f"
done

# The Qwen3.6-35B-A3B UD-Q4_K_M digest already in this directory's receipt.
if grep -q 'ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61' "$OUT"; then
  echo "REFUSING: the Qwen3.6-35B-A3B digest is in this run; that model is never a substitute." >&2
  exit 65
fi

log_line "=== MEASUREMENT RUN: QWEN4-35B-A3B + GAUSSIAN CONTROL ==="
run_logged "$CARGO_TARGET_DIR/release/examples/algebra_lane_test" \
  --gguf "$MODEL_MAIN" \
  --rep-layers 0,19,39 \
  --sweep-experts 32 \
  --full-natural \
  --gaussian-draws 64

# The arch line is the run's own statement of what it opened.
ARCH=$(sed -n 's/^GGUF opened: .*arch=\([^,]*\),.*$/\1/p' "$OUT" | head -n 1)
log_line "MEASURED_ARCH=$ARCH"
if [ "$ARCH" != "qwen4exp" ]; then
  echo "REFUSING: measured arch '$ARCH' is not qwen4exp (Qwen4-35B-A3B)." >&2
  exit 66
fi

log_line "=== TARGET DIR SIZE ==="
run_logged du -sm "$CARGO_TARGET_DIR"
