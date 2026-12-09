#!/bin/sh
# The one-pass multi-fold REAP + serving-profile lane on Qwen4-35B-A3B (arch qwen4exp), the
# DISTINCT model — Orca item 298 (dispatch task_341093f8ea4a).
#
# This is bench/results/algebra-lane/box-run-qwen4.sh's exact gate sequence and guard pattern,
# with the measurement swapped to the fold-profile CLI: prepare corpora → capture C1 (on-policy)
# and C2 (public domain) → mix → unfold → verify-equal → plan (sidecar + 25/50/75 pruning table)
# → held-out eval (both corpora; measured tiered passes) → verify-serve.
#
#   BOXRUN_WORK=/home/ctown-admin/factory/omnigenous-fold-298/repo \
#     MODEL_DIR=/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m ./bench/results/fold-profile/box-run-qwen4.sh
#
# /mnt/rammodel is the tmpfs on the build box (10.0.63.10); the model lives in its
# qwen4-35b-a3b-ud-q4_k_m/ subdirectory: Qwen4-35B-A3B UD-Q4_K_M (two splits) + the PLE table.
#
# EVERY model load in this script is TIERED (`--tiered --tier-cap $TIER_CAP`): the untiered load
# owns all 256 x 40 experts in heap RAM — 23.95 GiB peak RSS on this box
# (bench/results/qwen4-35b-a3b/box-fourprompts-native.log), more than the box has free beside
# its tmpfs and the other lanes. Tiered, TIER_CAP experts per layer stay resident and every
# other expert is fetched from the file on demand through the per-layer LRU (bounded by the same
# budget): a fetched expert is the resident one bitwise, so the shards are the untiered run's.
# The footprint is therefore non-expert weights (~2.7 GB) + at most 2 x TIER_CAP x 2.17 MB x 40
# (residents + LRU) + one super-chunk's fetch transient (~1.1 GB: nearly every expert of a layer
# is touched by 256 rows). /usr/bin/time -v records each model step's exact peak RSS.
#
# Knobs (environment): DATA_DIR, ART_DIR, FLOOR_MB (6000), MIN_MEM_AVAIL_GB (8), TIER_CAP (16),
#   MAX_TRAJS_CAL (24), MAX_TOK_CAL (1024), MAX_TRAJS_HELD (12), MAX_TOK_HELD (800),
#   EVAL_C2 (1), CARGO_TARGET_DIR (defaults to the lane's dedicated dir).
#
# Exit codes beyond the commands' own: 2 no GGUF; 3 below the disk floor; 4 below the memory
# floor; 64 a Qwen3.x path; 65 the Qwen3.6 digest; 66 a non-qwen4exp arch; 67 a split's size or
# digest differs from the pinned receipt.
set -eu

CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/home/ctown-admin/factory/.target/omnigenous-fold-298}"
export CARGO_TARGET_DIR
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_INCREMENTAL=0
mkdir -p "$CARGO_TARGET_DIR"

: "${BOXRUN_WORK:?set BOXRUN_WORK to the worktree directory on the box}"
cd "$BOXRUN_WORK"
MODEL_DIR="${MODEL_DIR:-/mnt/rammodel/qwen4-35b-a3b-ud-q4_k_m}"
DATA_DIR="${DATA_DIR:-/home/ctown-admin/factory/omnigenous-fold-298/data}"
ART_DIR="${ART_DIR:-/home/ctown-admin/factory/omnigenous-fold-298/artifacts}"
FLOOR_MB="${FLOOR_MB:-6000}"
MIN_MEM_AVAIL_GB="${MIN_MEM_AVAIL_GB:-8}"
TIER_CAP="${TIER_CAP:-16}"
MAX_TRAJS_CAL="${MAX_TRAJS_CAL:-24}"
MAX_TOK_CAL="${MAX_TOK_CAL:-1024}"
MAX_TRAJS_HELD="${MAX_TRAJS_HELD:-12}"
MAX_TOK_HELD="${MAX_TOK_HELD:-800}"
EVAL_C2="${EVAL_C2:-1}"
mkdir -p "$DATA_DIR" "$ART_DIR"

# ── the floors: never start below them (Orca item 298: df -m / >= 6000) ───────────────────────
AVAIL_MB=$(df -m / | tail -n 1 | awk '{print $4}')
[ "$AVAIL_MB" -ge "$FLOOR_MB" ] || {
  echo "REFUSING: df -m / reports ${AVAIL_MB} MB free, below the ${FLOOR_MB} MB floor (another lane is consuming the disk; re-run later)." >&2
  exit 3
}
mem_avail_gb() { awk '/^MemAvailable:/ {print int($2 / 1024 / 1024)}' /proc/meminfo; }
MEM_AVAIL_GB=$(mem_avail_gb)
[ "$MEM_AVAIL_GB" -ge "$MIN_MEM_AVAIL_GB" ] || {
  echo "REFUSING: MemAvailable is ${MEM_AVAIL_GB} GiB, below the ${MIN_MEM_AVAIL_GB} GiB floor (the tiered capture at TIER_CAP=${TIER_CAP} measured its peak RSS in this run's step.time files; the untiered load measured 23.95 GiB)." >&2
  exit 4
}
# Re-checked before every model step: the box's other lanes move, and the swap is full.
mem_floor_or_exit() {
  now=$(mem_avail_gb)
  [ "$now" -ge "$MIN_MEM_AVAIL_GB" ] || {
    echo "REFUSING: MemAvailable fell to ${now} GiB before '$1', below the ${MIN_MEM_AVAIL_GB} GiB floor." >&2
    exit 4
  }
}

# ── resolve the main split, then refuse anything that is not Qwen4 ────────────────────────────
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

OUT="$ART_DIR/fold_profile_results_qwen4.txt"
: > "$OUT"

log_line() {
  printf '%s\n' "$1"
  printf '%s\n' "$1" >> "$OUT"
}

run_logged() {
  if "$@" > "$ART_DIR/step.log" 2>&1; then
    cat "$ART_DIR/step.log"
    cat "$ART_DIR/step.log" >> "$OUT"
  else
    rc=$?
    cat "$ART_DIR/step.log"
    cat "$ART_DIR/step.log" >> "$OUT"
    return "$rc"
  fi
}

# A model step of the fold-profile CLI, three streams kept apart: stdout → step.log (the
# receipt); stderr → step.err MINUS the per-fetch lines (`[moe-tiers] layer l expert e: fetched
# | cache hit ...`, one per fetch event — hundreds of thousands a tiered capture on this model),
# which are COUNTED into step.fetches instead (the tier bill on stdout carries the counters);
# /usr/bin/time -v → step.time (the exact peak RSS, wall and CPU time). All three go to $OUT.
run_fp() {
  step_label="$1"
  shift
  mem_floor_or_exit "$step_label"
  rm -f "$ART_DIR/err.fifo" "$ART_DIR/step.fetches"
  mkfifo "$ART_DIR/err.fifo"
  awk -v cf="$ART_DIR/step.fetches" \
    '/^\[moe-tiers\] layer [0-9]+ expert [0-9]+: (fetched|cache hit) / { n++; next } { print } END { printf "%d\n", n + 0 > cf }' \
    < "$ART_DIR/err.fifo" > "$ART_DIR/step.err" &
  awk_pid=$!
  rc=0
  /usr/bin/time -v -o "$ART_DIR/step.time" "$@" > "$ART_DIR/step.log" 2> "$ART_DIR/err.fifo" || rc=$?
  wait "$awk_pid"
  cat "$ART_DIR/step.log"
  cat "$ART_DIR/step.log" >> "$OUT"
  cat "$ART_DIR/step.err"
  cat "$ART_DIR/step.err" >> "$OUT"
  FETCHES=$(cat "$ART_DIR/step.fetches" 2>/dev/null || echo 0)
  PEAK_KB=$(awk -F': ' '/Maximum resident set size/ {print $2}' "$ART_DIR/step.time")
  WALL=$(awk -F': ' '/Elapsed \(wall clock\)/ {print $2}' "$ART_DIR/step.time")
  log_line "[step] $step_label: /usr/bin/time -v peak RSS ${PEAK_KB} kB ($(awk -v k="$PEAK_KB" 'BEGIN {printf "%.2f", k / 1048576}') GiB), wall ${WALL}, MemAvailable now $(mem_avail_gb) GiB, stderr fetch lines counted ${FETCHES} (not kept), exit ${rc}"
  rm -f "$ART_DIR/err.fifo"
  return "$rc"
}

step() {
  log_line ""
  log_line "=== $1 ==="
}

step "MODEL IDENTITY (Qwen4-35B-A3B; never Qwen3.6)"
log_line "MODEL_MAIN=$MODEL_MAIN"
log_line "MODEL_DIR=$MODEL_DIR"
log_line "TIER_CAP=$TIER_CAP experts resident per layer on every model step (--tiered); the untiered load is never attempted (23.95 GiB peak RSS on this box)"
run_logged sh -c "df -h '$MODEL_DIR' | tail -n 1"

step "ENV"
run_logged uname -a
run_logged rustc --version
run_logged cargo --version
run_logged sh -c "lscpu | grep -E 'Model name|CPU\(s\):' | head -n 2"
run_logged sh -c "free -m | head -n 2; df -m / | tail -n 1; cat /proc/loadavg"
log_line "CARGO_TARGET_DIR=$CARGO_TARGET_DIR"
log_line "MIN_MEM_AVAIL_GB=$MIN_MEM_AVAIL_GB FLOOR_MB=$FLOOR_MB"

step "INPUT VERIFICATION (stat + sha256 of every split, against the pinned receipt)"
# The receipt pinned by the download lane (PINS.txt / RECEIPT.txt beside the weights):
#   unsloth/Qwen4-35B-A3B-GGUF rev 252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c
#   00001-of-00002: 23664328800 bytes sha256 d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433
#   00002-of-00002: 11520258240 bytes sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
PIN_BYTES_1=23664328800
PIN_SHA_1=d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433
PIN_BYTES_2=11520258240
PIN_SHA_2=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
for f in "$MODEL_DIR"/*.gguf; do
  [ -e "$f" ] || continue
  run_logged stat -c '%n %s' "$f"
  actual_sha=$(sha256sum "$f" | awk '{print $1}')
  actual_bytes=$(stat -c '%s' "$f")
  log_line "sha256 $actual_sha  $f"
  case "$f" in
    *00001-of-*)
      [ "$actual_bytes" = "$PIN_BYTES_1" ] && [ "$actual_sha" = "$PIN_SHA_1" ] || {
        echo "REFUSING: $f differs from the pinned receipt ($actual_bytes bytes / $actual_sha)." >&2
        exit 67
      }
      ;;
    *00002-of-*)
      [ "$actual_bytes" = "$PIN_BYTES_2" ] && [ "$actual_sha" = "$PIN_SHA_2" ] || {
        echo "REFUSING: $f differs from the pinned receipt ($actual_bytes bytes / $actual_sha)." >&2
        exit 67
      }
      ;;
  esac
done
run_logged cat "$MODEL_DIR/PINS.txt"

# The Qwen3.6-35B-A3B UD-Q4_K_M digest already in the algebra lane's receipt: never a substitute.
if grep -q 'ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61' "$OUT"; then
  echo "REFUSING: the Qwen3.6-35B-A3B digest is in this run; that model is never a substitute." >&2
  exit 65
fi

step "FMT & CLIPPY"
run_logged cargo fmt -p peregrine -- --check
run_logged cargo clippy -p peregrine --lib --bin fold-profile -- -D warnings

step "TARGETED UNIT TESTS (the fold laws, without the 35 GB model)"
# The receipt's exact filter: the broad `fold_` filter also drags in the pre-existing
# `countlm_serve::tests::modelfold_written_artifact_loads_and_scores_identically` failure
# (identical on origin/main; outside this lane) and turns the step's 21/1 into exit 101.
if run_fp "unit tests" cargo test -p peregrine --lib -- fold_profile fold_prune observe_merge_weighted; then
  log_line "UNIT_TESTS=PASS"
else
  rc=$?
  log_line "UNIT_TESTS=FAIL_EXIT_${rc}"
  exit "$rc"
fi

step "RELEASE BUILD"
RUSTFLAGS="-C target-cpu=native" run_logged cargo build --release -p peregrine --bin fold-profile
FP="$CARGO_TARGET_DIR/release/fold-profile"
[ -x "$FP" ] || { echo "REFUSING: no fold-profile binary at $FP" >&2; exit 2; }

step "CORPORA (pinned revisions; C1 on-policy MIT, C2 public domain CC0)"
if [ ! -s "$DATA_DIR/c2_cal.jsonl" ] || [ ! -s "$DATA_DIR/c1_cal.jsonl" ]; then
  run_logged python3 bench/results/fold-profile/prepare_corpora.py --out "$DATA_DIR"
fi
run_logged cat "$DATA_DIR/SOURCES.md"
run_logged sh -c "wc -l $DATA_DIR/c1_cal.jsonl $DATA_DIR/c1_heldout.jsonl $DATA_DIR/c2_cal.jsonl $DATA_DIR/c2_heldout.jsonl"
# the probe prompt as a plain-text file for verify-serve
run_logged python3 -c "import json,sys; r=json.loads(open(sys.argv[1]).readline()); open(sys.argv[2],'w').write(r['full_text'])" "$DATA_DIR/probe.jsonl" "$DATA_DIR/probe.txt"

COMMON="--prec q4 --chunk 64 --prefill-rows 256 --kv-bytes-elem 2"
TIERED="--tiered --tier-cap $TIER_CAP"

step "PROBE (smoke: one shortest trajectory, tiered; prints the load, the tier plan, the prefill throughput, the audits, the tier bill)"
run_fp "probe capture" "$FP" capture --model "$MODEL_MAIN" --corpus "$DATA_DIR/probe.jsonl" --corpus-id probe \
  --out "$ART_DIR/probe.wfshard" $COMMON $TIERED --max-trajs 1
run_logged "$FP" inspect "$ART_DIR/probe.wfshard"
# the planner's bytes per expert as the CLI printed them, for verify-serve's --tier-bytes
PLAN_BYTES=$(sed -n 's/.* experts of \([0-9][0-9]*\) B at Q4 .*/\1/p' "$OUT" | head -n 1)
[ -n "$PLAN_BYTES" ] || PLAN_BYTES=1966080
log_line "PLAN_BYTES_PER_EXPERT=$PLAN_BYTES (verify-serve --tier-bytes = TIER_CAP x this = $((TIER_CAP * PLAN_BYTES)) B/layer)"

step "CAPTURE C1 (on-policy, MIT) — one teacher-forced pass, tiered"
run_fp "capture C1" "$FP" capture --model "$MODEL_MAIN" --corpus "$DATA_DIR/c1_cal.jsonl" --corpus-id c1_onpolicy \
  --out "$ART_DIR/c1_cal.wfshard" $COMMON $TIERED --max-trajs "$MAX_TRAJS_CAL" --max-tokens-per-traj "$MAX_TOK_CAL"

step "CAPTURE C2 (public domain, CC0) — one teacher-forced pass, tiered"
run_fp "capture C2" "$FP" capture --model "$MODEL_MAIN" --corpus "$DATA_DIR/c2_cal.jsonl" --corpus-id c2_public_domain \
  --out "$ART_DIR/c2_cal.wfshard" $COMMON $TIERED --max-trajs "$MAX_TRAJS_CAL" --max-tokens-per-traj "$MAX_TOK_CAL"

step "MIX (C1 + C2), then UNFOLD C2 — the group identity"
run_logged "$FP" mix --out "$ART_DIR/mix_c1c2.wfshard" --corpus-id mix_c1c2 "1:$ART_DIR/c1_cal.wfshard" "1:$ART_DIR/c2_cal.wfshard"
run_logged "$FP" unfold --from "$ART_DIR/mix_c1c2.wfshard" --subtract "$ART_DIR/c2_cal.wfshard" --out "$ART_DIR/c1_unfolded.wfshard"
# strict identity is expected when C2's maxima never exceeded C1's; exit 2 = Abelian-identical with
# the maxima an upper bound (the differing maxima are printed, named); exit 1 = the group law broke
if "$FP" verify-equal "$ART_DIR/c1_unfolded.wfshard" "$ART_DIR/c1_cal.wfshard" > "$ART_DIR/step.log" 2>&1; then
  cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"; log_line "UNFOLD_VERIFY=IDENTICAL"
else
  rc=$?
  cat "$ART_DIR/step.log"; cat "$ART_DIR/step.log" >> "$OUT"
  [ "$rc" -eq 2 ] && log_line "UNFOLD_VERIFY=ABELIAN_IDENTICAL_MAXIMA_UPPER_BOUND" || { log_line "UNFOLD_VERIFY=FAILED_EXIT_${rc}"; exit "$rc"; }
fi
# X + X − X == X strictly, maxima included
run_logged "$FP" mix --out "$ART_DIR/c1_twice.wfshard" --corpus-id c1_twice "1:$ART_DIR/c1_cal.wfshard" "1:$ART_DIR/c1_cal.wfshard"
run_logged "$FP" unfold --from "$ART_DIR/c1_twice.wfshard" --subtract "$ART_DIR/c2_cal.wfshard" --out "$ART_DIR/c1_minus_wrong.wfshard" && {
  log_line "UNFOLD_WRONG=ACCEPTED (unexpected: subtracting a corpus not in the mix must refuse)"
  exit 1
} || log_line "UNFOLD_WRONG=REFUSED (subtracting a corpus that is not in the mix fails closed)"
run_logged "$FP" unfold --from "$ART_DIR/c1_twice.wfshard" --subtract "$ART_DIR/c1_cal.wfshard" --out "$ART_DIR/c1_again.wfshard"
run_logged "$FP" verify-equal "$ART_DIR/c1_again.wfshard" "$ART_DIR/c1_cal.wfshard"

step "PLAN (weights-SHA-256 + quant keyed .wfprof sidecar; exact sidecar bytes; the 25/50/75 pruning table)"
run_logged "$FP" plan --shard "$ART_DIR/mix_c1c2.wfshard" --out "$ART_DIR/model_mix.wfprof" \
  --mode saliency --lambda 10.0 --moe-dff 512 --cold-bound 500 \
  --prune-json "$ART_DIR/prune_table_mix.json" --export-tally "$ART_DIR/tally_mix.txt" --export-heads "$ART_DIR/heads_mix.sfhead"
run_logged "$FP" plan --shard "$ART_DIR/c1_cal.wfshard" --out "$ART_DIR/model_c1.wfprof" \
  --mode saliency --lambda 10.0 --moe-dff 512 --cold-bound 500 --prune-json "$ART_DIR/prune_table_c1.json"
run_logged "$FP" inspect "$ART_DIR/model_mix.wfprof"
run_logged sh -c "stat -c '%n %s' $ART_DIR/model_mix.wfprof $ART_DIR/model_c1.wfprof"

step "HELD-OUT EVAL C1 (whole trajectories; both passes tiered with the C1 profile's plan: trace pass + the measured pass's hit rate, cold bytes/token)"
run_fp "eval C1" "$FP" eval --model "$MODEL_MAIN" --heldout "$DATA_DIR/c1_heldout.jsonl" \
  --profile "$ART_DIR/model_c1.wfprof" --shard "$ART_DIR/c1_cal.wfshard" \
  --mixed-profile "$ART_DIR/model_mix.wfprof" $COMMON $TIERED \
  --max-trajs "$MAX_TRAJS_HELD" --max-tokens-per-traj "$MAX_TOK_HELD" --caps 26,64,120

if [ "$EVAL_C2" = "1" ]; then
  step "HELD-OUT EVAL C2 (the public-domain corpus, its own held-out books; both passes tiered with the mixed profile's plan)"
  run_fp "eval C2" "$FP" eval --model "$MODEL_MAIN" --heldout "$DATA_DIR/c2_heldout.jsonl" \
    --profile "$ART_DIR/model_mix.wfprof" --shard "$ART_DIR/c2_cal.wfshard" \
    --mixed-profile "$ART_DIR/model_c1.wfprof" $COMMON $TIERED \
    --max-trajs "$MAX_TRAJS_HELD" --max-tokens-per-traj "$MAX_TOK_HELD" --caps 26,64,120
fi

step "VERIFY-SERVE (fail-closed hash; tiered load at the same cap; replan preserves greedy decode bit-for-bit)"
run_fp "verify-serve" "$FP" verify-serve --model "$MODEL_MAIN" --profile "$ART_DIR/model_mix.wfprof" \
  --prompt-file "$DATA_DIR/probe.txt" --gen-tokens 16 --tier-bytes "$((TIER_CAP * PLAN_BYTES))" --prec q4

# The CLI reads the GGUF's own general.architecture key before any load (exit 66 on anything but
# qwen4exp); the run's statement of what it opened is that line.
ARCH=$(sed -n 's/^\[identity\] GGUF arch=\([^ ]*\) .*$/\1/p' "$OUT" | head -n 1)
log_line "MEASURED_ARCH=$ARCH"
if [ "$ARCH" != "qwen4exp" ]; then
  echo "REFUSING: measured arch '$ARCH' is not qwen4exp (Qwen4-35B-A3B)." >&2
  exit 66
fi

step "PEAK RSS OF EVERY MODEL STEP (the [step] lines above: /usr/bin/time -v Maximum resident set size, wall clock, MemAvailable after)"
grep -E '^\[step\] ' "$OUT" || true

step "TARGET DIR SIZE"
run_logged du -sm "$CARGO_TARGET_DIR"
run_logged sh -c "df -m / | tail -n 1; free -m | head -n 2; cat /proc/loadavg"
log_line "DONE: raw log $OUT; artifacts under $ART_DIR"
