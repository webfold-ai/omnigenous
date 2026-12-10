#!/bin/sh
# The fold-profile CLI end to end on the TINY qwen4exp fixture (Orca item 298).
#
# This is the CLI plumbing proof on a REAL `qwen4exp` GGUF (DeltaNet + QSA + MoE, a few MB):
# capture → mix → unfold → verify-equal → plan (sidecar + 25/50/75 pruning table) → eval (with the
# measured tiered pass) → verify-serve. Every number it prints is the TINY fixture's shape, NOT
# Qwen4-35B-A3B's: box-run-qwen4.sh is the 35B run. Both scripts share one CLI; this one runs in
# seconds and needs no floor beyond a build.
#
#   BOXRUN_WORK=/home/ctown-admin/factory/omnigenous-fold-298/repo \
#     ./bench/results/fold-profile/box-run-tiny.sh
set -eu

CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/home/ctown-admin/factory/.target/omnigenous-fold-298}"
export CARGO_TARGET_DIR
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
: "${BOXRUN_WORK:?set BOXRUN_WORK to the worktree directory on the box}"
cd "$BOXRUN_WORK"
FIXTURE_DIR="${FIXTURE_DIR:-/home/ctown-admin/factory/peewee-models/fixtures}"
DATA_DIR="${DATA_DIR:-/home/ctown-admin/factory/omnigenous-fold-298/data}"
ART_DIR="${ART_DIR:-/home/ctown-admin/factory/omnigenous-fold-298/artifacts-tiny}"
TINY_GGUF="${TINY_GGUF:-$FIXTURE_DIR/tiny-qwen4-00001-of-00002.gguf}"
mkdir -p "$ART_DIR" "$DATA_DIR"
[ -s "$TINY_GGUF" ] || { echo "REFUSING: no tiny qwen4exp fixture at $TINY_GGUF" >&2; exit 2; }
case "$TINY_GGUF" in
  *Qwen3*|*qwen3*) echo "REFUSING: a Qwen3.x path is never a substitute." >&2; exit 64 ;;
esac

OUT="$ART_DIR/fold_profile_results_tiny_qwen4exp.txt"
: > "$OUT"
log_line() { printf '%s\n' "$1"; printf '%s\n' "$1" >> "$OUT"; }
run_logged() {
  if "$@" > "$ART_DIR/step.log" 2>&1; then
    cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"
  else
    rc=$?; cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"; return "$rc"
  fi
}

log_line "=== TINY qwen4exp FIXTURE: CLI end-to-end (NOT the 35B numbers) ==="
log_line "TINY_GGUF=$TINY_GGUF"
run_logged stat -c '%n %s' "$TINY_GGUF"
run_logged sha256sum "$TINY_GGUF"
log_line "=== BUILD (dev profile, the test build's dependency tree) ==="
run_logged cargo build -p peregrine --bin fold-profile --offline
FP="$CARGO_TARGET_DIR/debug/fold-profile"
[ -x "$FP" ] || { echo "REFUSING: no fold-profile binary at $FP" >&2; exit 2; }

if [ ! -s "$DATA_DIR/c2_cal.jsonl" ] || [ ! -s "$DATA_DIR/c1_cal.jsonl" ]; then
  log_line "=== CORPORA ==="
  run_logged python3 bench/results/fold-profile/prepare_corpora.py --out "$DATA_DIR"
fi
run_logged python3 -c "import json,sys; r=json.loads(open(sys.argv[1]).readline()); open(sys.argv[2],'w').write(r['full_text'])" "$DATA_DIR/probe.jsonl" "$DATA_DIR/probe.txt"

COMMON="--prec q4 --chunk 64 --prefill-rows 256 --kv-bytes-elem 2"
log_line "=== CAPTURE C1 / C2 (tiny fixture) ==="
run_logged "$FP" capture --model "$TINY_GGUF" --corpus "$DATA_DIR/c1_cal.jsonl" --corpus-id c1_onpolicy --out "$ART_DIR/c1_cal.wfshard" $COMMON --max-trajs 24 --max-tokens-per-traj 1024
run_logged "$FP" capture --model "$TINY_GGUF" --corpus "$DATA_DIR/c2_cal.jsonl" --corpus-id c2_public_domain --out "$ART_DIR/c2_cal.wfshard" $COMMON --max-trajs 24 --max-tokens-per-traj 1024
log_line "=== TIERED CAPTURE == UNTIERED CAPTURE (tiny fixture: --tiered --tier-cap 1, one expert of two per layer on file; must be IDENTICAL, exit 0) ==="
run_logged "$FP" capture --model "$TINY_GGUF" --corpus "$DATA_DIR/c2_cal.jsonl" --corpus-id c2_public_domain --out "$ART_DIR/c2_cal_tiered.wfshard" $COMMON --tiered --tier-cap 1 --max-trajs 24 --max-tokens-per-traj 1024
if "$FP" verify-equal "$ART_DIR/c2_cal_tiered.wfshard" "$ART_DIR/c2_cal.wfshard" > "$ART_DIR/step.log" 2>&1; then
  cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"; log_line "TIERED_CAPTURE_VERIFY=IDENTICAL"
else
  rc=$?; cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"; log_line "TIERED_CAPTURE_VERIFY=FAILED_EXIT_${rc}"; exit "$rc"
fi
if cmp -s "$ART_DIR/c2_cal_tiered.wfshard" "$ART_DIR/c2_cal.wfshard"; then log_line "TIERED_CAPTURE_FILE=BYTE_IDENTICAL"; else log_line "TIERED_CAPTURE_FILE=DIFFERS"; exit 1; fi
log_line "=== MIX / UNFOLD / VERIFY-EQUAL (tiny fixture) ==="
run_logged "$FP" mix --out "$ART_DIR/mix_c1c2.wfshard" --corpus-id mix_c1c2 "1:$ART_DIR/c1_cal.wfshard" "1:$ART_DIR/c2_cal.wfshard"
run_logged "$FP" unfold --from "$ART_DIR/mix_c1c2.wfshard" --subtract "$ART_DIR/c2_cal.wfshard" --out "$ART_DIR/c1_unfolded.wfshard"
if "$FP" verify-equal "$ART_DIR/c1_unfolded.wfshard" "$ART_DIR/c1_cal.wfshard" > "$ART_DIR/step.log" 2>&1; then
  cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"; log_line "UNFOLD_VERIFY=IDENTICAL"
else
  rc=$?; cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"
  [ "$rc" -eq 2 ] && log_line "UNFOLD_VERIFY=ABELIAN_IDENTICAL_MAXIMA_UPPER_BOUND" || { log_line "UNFOLD_VERIFY=FAILED_EXIT_${rc}"; exit "$rc"; }
fi
log_line "=== PLAN (sidecar bytes, prune table; tiny fixture) ==="
run_logged "$FP" plan --shard "$ART_DIR/mix_c1c2.wfshard" --out "$ART_DIR/model_mix.wfprof" --mode saliency --lambda 10.0 --cold-bound 500 --prune-json "$ART_DIR/prune_table_mix.json"
run_logged "$FP" plan --shard "$ART_DIR/c1_cal.wfshard" --out "$ART_DIR/model_c1.wfprof" --mode saliency --lambda 10.0 --cold-bound 500
run_logged "$FP" inspect "$ART_DIR/model_mix.wfprof"
log_line "=== HELD-OUT EVAL C1 + C2 (with the measured tiered pass; tiny fixture) ==="
run_logged "$FP" eval --model "$TINY_GGUF" --heldout "$DATA_DIR/c1_heldout.jsonl" --profile "$ART_DIR/model_c1.wfprof" --shard "$ART_DIR/c1_cal.wfshard" --mixed-profile "$ART_DIR/model_mix.wfprof" $COMMON --tiered --tier-cap 64 --max-trajs 12 --max-tokens-per-traj 800
run_logged "$FP" eval --model "$TINY_GGUF" --heldout "$DATA_DIR/c2_heldout.jsonl" --profile "$ART_DIR/model_mix.wfprof" --shard "$ART_DIR/c2_cal.wfshard" --mixed-profile "$ART_DIR/model_c1.wfprof" $COMMON --tiered --tier-cap 64 --max-trajs 12 --max-tokens-per-traj 800
log_line "=== VERIFY-SERVE (tiny fixture) ==="
run_logged "$FP" verify-serve --model "$TINY_GGUF" --profile "$ART_DIR/model_mix.wfprof" --prompt-file "$DATA_DIR/probe.txt" --gen-tokens 16 --tier-bytes 52428800 --prec q4
ARCH=$(sed -n 's/^\[identity\] GGUF arch=\([^ ]*\) .*$/\1/p' "$OUT" | head -n 1)
log_line "MEASURED_ARCH=$ARCH (the tiny fixture; Qwen4-35B-A3B is NOT RUN here)"
[ "$ARCH" = "qwen4exp" ] || { echo "REFUSING: arch '$ARCH' is not qwen4exp." >&2; exit 66; }
log_line "DONE: raw log $OUT"
