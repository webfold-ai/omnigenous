#!/bin/bash
# item523 — native Bonsai 2.5-27B on peregrine: verify the staged GGUF against the official pin,
# take the load accounting (--info: the bytes the device path would upload at this carrier), then
# the scored rows and the matched ~256 / ~2K rows, under the item lease.
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
#
#   item523-bonsai-bench.sh cpu|gpu <q2|q4> [n_prompt=256,2048] [n_gen=128] [ctx=4096] [repeat=3]
#
# gpu: the bench is only launched when the measured device face at this carrier fits the free
# VRAM less a stated margin (KV + scratch + staging); otherwise the run records FIT-REFUSED with
# the numbers and stops — a known unfitting plan is never launched. PTQ1_0 has no native loader
# and is not relabelled: ITEM523_VARIANT stays PQ2_0-mtp.
# Greedy, one slot, thinking off, a fresh state per request, MTP OFF (the draft block is skipped
# by the loader; speculative decoding is not wired natively).
#
# Environment: ITEM523_WORK (required), ITEM523_SOURCE (the GGUF directory, required), ITEM523_BIN
# (the examples dir), ITEM523_RUN (logs), ITEM523_DURABLE (optional), ITEM523_VARIANT (optional),
# ITEM523_BONSAI_SHA256 (optional; the official pin), ITEM523_GPU_MARGIN_MIB (default 650).
set -u
umask 077
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the GGUF directory}"
VARIANT=${ITEM523_VARIANT:-Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf}
PIN=${ITEM523_BONSAI_SHA256:-ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23}
GGUF=$ITEM523_SOURCE/$VARIANT
BINDIR=${ITEM523_BIN:-$ITEM523_WORK/target/release/examples}
BIN=$BINDIR/bonsai25_bench
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
RECEIPTS=$ITEM523_WORK/bonsai-native
DURABLE=${ITEM523_DURABLE:-}
MARGIN=${ITEM523_GPU_MARGIN_MIB:-650}
MODE=${1:-cpu}; CARRIER=${2:-q2}; NP=${3:-256,2048}; NG=${4:-128}; CTX=${5:-4096}; REPEAT=${6:-3}
mkdir -p "$RECEIPTS" "$RUN"
TAG=$RUN/bonsai-$MODE-$CARRIER-$(date -u +%Y%m%dT%H%M%SZ)
LOG=$TAG.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
say() { echo "$(at) $*"; }
say "##### bonsai $MODE $CARRIER: mem_mib=$(avail) vram_free_mib=$(vfree) gguf=$VARIANT"
[ -x "$BIN" ] || { say "no binary at $BIN"; exit 66; }
[ -e "$GGUF" ] || { say "no GGUF at $GGUF"; exit 66; }
# ── the pin: the staged file IS the official revision's bytes, or nothing runs ────────────────
GOT=$(sha256sum -- "$GGUF" | awk '{print $1}')
BYTES=$(stat -c %s -- "$GGUF")
if [ "$GOT" != "$PIN" ]; then say "PIN-REFUSED: sha256 $GOT is not the official pin $PIN"; exit 74; fi
say "pin verified: $VARIANT $BYTES bytes sha256 $GOT"
( while true; do echo "$(at) mem_mib=$(avail) root_mib=$(df -Pm / | awk 'NR==2 {print $4}') load=$(cut -d' ' -f1 /proc/loadavg)"; sleep 2; done ) > "$TAG.mem" & SP2=$!
( while true; do echo "$(at) $(nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader)"; sleep 1; done ) > "$TAG.vram" & SP1=$!
cleanup() {
  kill $SP1 $SP2 2>/dev/null; wait $SP1 $SP2 2>/dev/null
  cp -- "$TAG".* "$RECEIPTS/" 2>/dev/null
  if [ -n "$DURABLE" ] && mkdir -p "$DURABLE/bonsai-native" 2>/dev/null; then cp -- "$TAG".* "$DURABLE/bonsai-native/" 2>/dev/null; fi
  say "##### end: receipts $RECEIPTS/$(basename "$TAG").*"
}
trap cleanup EXIT
unset SERVEFOLD_GPU SERVEFOLD_GPU_PREFILL SERVEFOLD_VRAM_POOL SERVEFOLD_MOE_TIERS SERVEFOLD_Q2SB
# ── gpu: the load accounting first (a CPU load reads the device bytes off the Model), then the
#    fit decision; cpu: ONE load serves the load row and every row (a load is minutes at this size)
if [ "$MODE" = gpu ]; then
  say "== info at $CARRIER (SERVEFOLD_GPU_FACE=1: the device face is built and counted, no context is)"
  SERVEFOLD_GPU_FACE=1 nice -n 5 "$BIN" "$GGUF" "$CARRIER" 0 0 "$CTX" --info > "$TAG.info.jsonl" 2> "$TAG.info.err"
  rc=$?; say "info rc=$rc"; [ $rc -eq 0 ] || { tail -5 "$TAG.info.err"; exit $rc; }
  cat "$TAG.info.jsonl"
  DEV=$(grep -m1 '"kind":"load"' "$TAG.info.jsonl" | sed -n 's/.*"device_face_mib":\([0-9.]*\).*/\1/p')
  VF=$(vfree)
  say "device face at $CARRIER: ${DEV:-?} MiB against vram free $VF MiB (margin $MARGIN for KV, scratch, staging)"
  NEED=$(awk -v d="${DEV:-999999}" -v m="$MARGIN" 'BEGIN { printf "%d", d + m }')
  if [ "${VF:-0}" -lt "$NEED" ]; then
    say "FIT-REFUSED: $NEED MiB needed (face ${DEV} + margin $MARGIN) > $VF MiB free — not launching; the selective-residency path is not in this build"
    echo "FIT-REFUSED mode=gpu carrier=$CARRIER device_face_mib=${DEV:-?} margin_mib=$MARGIN vram_free_mib=$VF" > "$TAG.fit"
    exit 73
  fi
  export SERVEFOLD_GPU=1 DEC_SPLITK=65536
fi
say "== rows: ctx $NP, max_new $NG, repeat $REPEAT, gpu_asked=${SERVEFOLD_GPU:-unset}${ITEM523_NLL:+, nll text set}"
ARGS=(--repeat "$REPEAT" --parity "$TAG.parity.json")
[ -n "${ITEM523_NLL:-}" ] && ARGS+=(--nll "$ITEM523_NLL")
nice -n 5 "$BIN" "$GGUF" "$CARRIER" "$NP" "$NG" "$CTX" "${ARGS[@]}" > "$TAG.rows.jsonl" 2> "$TAG.rows.err"
say "rows rc=$?"
grep -E '"kind":"(load|nll|determinism|end)"' "$TAG.rows.jsonl" | cut -c1-400
# plain rows are the scored prompts; the ~N fixtures ride inside their repeat wrappers
jq -c 'select(.kind == "row") | {name, pt: .prompt_tokens, out: .out_tokens, ttft_ms, decode_tok_s, strict_pass, answer: (.answer_visible|.[0:80])}' "$TAG.rows.jsonl" 2>/dev/null
jq -c 'select(.row != null) | {repeat, n: .row.name, pt: .row.prompt_tokens, out: .row.out_tokens, ttft_ms: .row.ttft_ms, prefill_tok_s: .row.prefill_tok_s, dec: .row.decode_tok_s, step_med: .row.decode_step_ms_median}' "$TAG.rows.jsonl" 2>/dev/null
