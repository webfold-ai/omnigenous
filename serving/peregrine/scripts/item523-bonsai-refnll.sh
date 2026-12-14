#!/bin/bash
# item523 — the reference side of the teacher-forced control: the PrismML llama.cpp REFERENCE
# runtime's perplexity on the same text the native bench scored with `--nll` (CPU, no speculation,
# the same GGUF). Read the two numbers side by side: a coherent native load sits near this; a
# broken one does not. The reference is a labelled control, never a speed denominator.
#   item523-bonsai-refnll.sh <text-file> [ctx=1024]
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
# Environment: ITEM523_PRISM (required), ITEM523_SOURCE (required), ITEM523_VARIANT, ITEM523_RUN,
# ITEM523_WORK (receipts).
set -u
umask 077
: "${ITEM523_PRISM:?ITEM523_PRISM must name the reference runtime directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the GGUF directory}"
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
VARIANT=${ITEM523_VARIANT:-Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf}
GGUF=$ITEM523_SOURCE/$VARIANT
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
TEXT=${1:?text file}; CTX=${2:-1024}
TAG=$RUN/refnll-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$TAG" "$ITEM523_WORK/bonsai-native"
LOG=$TAG/refnll.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
say "##### reference nll: $($ITEM523_PRISM/llama-cli --version 2>&1 | sed -n 2p) on $VARIANT, cpu -ngl 0, ctx $CTX, text $TEXT ($(wc -c < "$TEXT") bytes)"
t0=$(date +%s.%N)
"$ITEM523_PRISM/llama-perplexity" -m "$GGUF" -f "$TEXT" -ngl 0 -t 8 -c "$CTX" > "$TAG/ref.raw" 2> "$TAG/ref.err"
rc=$?
t1=$(date +%s.%N)
say "rc=$rc wall=$(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.1f", b-a}')s"
NLL=$(grep -o -E "NLL = [0-9.]+" "$TAG/ref.raw" "$TAG/ref.err" | tail -1 | sed 's/.*NLL = //')
PPL=$(grep -o -E "PPL = [0-9.]+" "$TAG/ref.raw" "$TAG/ref.err" | tail -1 | sed 's/.*PPL = //')
[ -z "$NLL" ] && NLL=$(grep -o -E "Perplexity: [0-9.]+" "$TAG/ref.raw" "$TAG/ref.err" | tail -1 | sed 's/.*Perplexity: //')
grep -E "n_ctx|load_tensors|type +[a-z0-9_]+: +[0-9]+ tensors|print_info: vocab type|tokens per second|total time" "$TAG/ref.err" | cut -c1-140 | head -12
jq -n --argjson rc "$rc" --arg nll "${NLL:-null}" --arg ppl "${PPL:-null}" --arg build "$($ITEM523_PRISM/llama-cli --version 2>&1 | sed -n 2p)" \
  '{kind: "reference_nll", runtime: $build, rc: $rc, nll_nats_per_token: ($nll | if . == "null" then null else tonumber end), ppl: ($ppl | if . == "null" then null else tonumber end), bits_per_token: ($nll | if . == "null" then null else (. / 0.6931471805599453) end)}' > "$TAG/refnll.json"
cat "$TAG/refnll.json"
cp -- "$TAG"/* "$ITEM523_WORK/bonsai-native/" 2>/dev/null
say "##### done: $TAG"
