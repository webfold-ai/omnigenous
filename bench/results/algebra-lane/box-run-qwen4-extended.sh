#!/bin/sh
# The EXTENDED algebra measurements on Qwen4-35B-A3B (arch qwen4exp), the DISTINCT model:
#   (1) block-circulant energy check on the MoE expert matrices,
#   (2) expert-pair difference-lane energy (W_i + W_j vs W_i - W_j),
#   (3) attention/indexer geometry and the RoPE frequency-band energy audit
#   -- each against a matched Gaussian control, from serving/peregrine/examples/algebra_extended_qwen4.rs.
#
# This is box-run-qwen4.sh's exact gate sequence and the same three hard guards against the one
# mistake the owner ruled out (2026-12-09): never substitute or test Qwen3.6-35B-A3B for Qwen4.
#
#   BOXRUN_WORK=/home/ctown-admin/factory/omniguous-algebra-297-ext \
#     MODEL_DIR=/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m ./bench/results/algebra-lane/box-run-qwen4-extended.sh
#
# /mnt/rammodel is the 40 GiB tmpfs on the build box (10.0.63.10); the model lives in its
# qwen4-35b-a3b-ud-q4_k_m/ subdirectory: Qwen4-35B-A3B UD-Q4_K_M (23.66 GB) + the PLE/Engram table
# (11.52 GB). The dedicated target dir is this lane's alone and is deleted when the run is over.
set -eu
export CARGO_TARGET_DIR=/home/ctown-admin/factory/.target/omnigenous-algebra-297-ext
mkdir -p "$CARGO_TARGET_DIR"

: "${BOXRUN_WORK:?set BOXRUN_WORK to the worktree directory on the box}"
cd "$BOXRUN_WORK"
MODEL_DIR="${MODEL_DIR:-/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m}"
EXAMPLE=algebra_extended_qwen4

# ── the root disk must have room for the build (the model itself never touches it) ────────────
ROOT_FREE_MB=$(df -m / | awk 'NR==2 {print $4}')
if [ "$ROOT_FREE_MB" -lt 6000 ]; then
  echo "REFUSING: only ${ROOT_FREE_MB} MB free on / (need >= 6000 MB for the build)." >&2
  exit 67
fi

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

OUT="$BOXRUN_WORK/algebra_extended_results_qwen4.txt"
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
log_line "ROOT_FREE_MB=$ROOT_FREE_MB"
run_logged sh -c "df -h '$MODEL_DIR' | tail -n 1"

log_line "=== SOURCE (the commit the build ran from) ==="
run_logged git -C "$BOXRUN_WORK" log --oneline -1
run_logged git -C "$BOXRUN_WORK" status --short --untracked-files=no

log_line "=== ENV ==="
run_logged uname -a
run_logged rustc --version
run_logged cargo --version
run_logged sh -c "lscpu | grep -E 'Model name|CPU\(s\):' | head -n 2"

log_line "=== FMT & CLIPPY ==="
run_logged rustfmt --edition 2021 --check serving/peregrine/examples/$EXAMPLE.rs
run_logged cargo clippy -p peregrine --example $EXAMPLE -- -D warnings

# The --locked attempt is kept for parity with box-run-qwen4.sh, but its exit code is NOT a
# reliable gate on this tree: with an unchanged Cargo.lock, `cargo test --locked -p peregrine
# --example ...` exited 101 on 5 of 6 consecutive runs in one lock state and on 2 of 6 in the
# other (2026-12-09, build box, cargo 1.96.0), while the tests passed 8/8 whenever cargo ran
# them. The fallback below guarantees the tests run; read the count from the `test result:` line.
log_line "=== UNIT TESTS (--locked check, fallback if workspace Cargo.lock stale at main) ==="
if cargo test --locked -p peregrine --example $EXAMPLE > "$BOXRUN_WORK/step.log" 2>&1; then
  cat "$BOXRUN_WORK/step.log"
  cat "$BOXRUN_WORK/step.log" >> "$OUT"
  log_line "LOCKED_TEST=PASS"
else
  rc=$?
  cat "$BOXRUN_WORK/step.log"
  cat "$BOXRUN_WORK/step.log" >> "$OUT"
  log_line "LOCKED_TEST=FAIL_EXIT_${rc}_FALLBACK_UNLOCKED"
  run_logged cargo test -p peregrine --example $EXAMPLE
fi

log_line "=== RELEASE BUILD ==="
RUSTFLAGS="-C target-cpu=native" run_logged cargo build --release -p peregrine --example $EXAMPLE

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

log_line "=== MEASUREMENT RUN: QWEN4-35B-A3B EXTENDED (block-circulant, expert-pair lanes, RoPE bands) + GAUSSIAN CONTROL ==="
run_logged "$CARGO_TARGET_DIR/release/examples/$EXAMPLE" \
  --gguf "$MODEL_MAIN" \
  --gaussian-draws 64 \
  --pair-replicates 2

# The arch line is the run's own statement of what it opened.
ARCH=$(sed -n 's/^GGUF opened: .*arch=\([^,]*\),.*$/\1/p' "$OUT" | head -n 1)
log_line "MEASURED_ARCH=$ARCH"
if [ "$ARCH" != "qwen4exp" ]; then
  echo "REFUSING: measured arch '$ARCH' is not qwen4exp (Qwen4-35B-A3B)." >&2
  exit 66
fi

log_line "=== TARGET DIR SIZE ==="
run_logged du -sm "$CARGO_TARGET_DIR"
