#!/bin/bash
# item523 — the reference-runtime parity control for the native Bonsai path. For every prompt the
# bench wrote to its --parity file: tokenize it and continue it greedily with the PrismML llama.cpp
# REFERENCE runtime (CPU, no speculation, the same GGUF), then compare — the prompt token count and
# ids, the generated text (common prefix, equality), the scored answers. The reference is a labelled
# control, never a speed denominator.
#   item523-bonsai-parity.sh <parity.json> [n=64] [ctx=512]
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
# Environment: ITEM523_PRISM (the reference runtime's directory, required), ITEM523_SOURCE (the GGUF
# directory, required), ITEM523_VARIANT (optional), ITEM523_RUN (logs), ITEM523_WORK (receipts).
set -u
umask 077
: "${ITEM523_PRISM:?ITEM523_PRISM must name the reference runtime directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the GGUF directory}"
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
VARIANT=${ITEM523_VARIANT:-Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf}
GGUF=$ITEM523_SOURCE/$VARIANT
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
PARITY=${1:?parity.json}; N=${2:-64}; CTX=${3:-512}
command -v jq >/dev/null || { echo "jq is needed"; exit 65; }
TAG=$RUN/parity-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$TAG" "$ITEM523_WORK/bonsai-native"
LOG=$TAG/parity.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
say "##### parity: reference $ITEM523_PRISM (build $($ITEM523_PRISM/llama-cli --version 2>&1 | sed -n 2p)) on $VARIANT, n=$N ctx=$CTX, cpu -ngl 0"
NRUNS=$(jq '.runs | length' "$PARITY")
say "runs: $NRUNS from $PARITY (native carrier $(jq -r .carrier "$PARITY"))"
for i in $(seq 0 $((NRUNS - 1))); do
  name=$(jq -r ".runs[$i].name" "$PARITY")
  jq -r ".runs[$i].prompt" "$PARITY" > "$TAG/$name.prompt"
  jq -r ".runs[$i].out_text_full // .runs[$i].answer_visible // \"\"" "$PARITY" > "$TAG/$name.native.txt"
  NATIVE_N=$(jq -r ".runs[$i].out_ids | length" "$PARITY" 2>/dev/null || echo 0)
  # the reference tokenization of the exact prompt text
  "$ITEM523_PRISM/llama-tokenize" -m "$GGUF" -f "$TAG/$name.prompt" --ids > "$TAG/$name.tok" 2> "$TAG/$name.tok.err"
  TOKN=$(tr -s ' \n' '\n' < "$TAG/$name.tok" | grep -c '^[0-9][0-9]*$')
  # the reference continuation: greedy, CPU, no speculation
  "$ITEM523_PRISM/llama-completion" -m "$GGUF" -f "$TAG/$name.prompt" -n "$N" --temp 0 -ngl 0 -t 8 -c "$CTX" --no-warmup > "$TAG/$name.ref.raw" 2> "$TAG/$name.ref.err"
  rc=$?
  # llama-completion prints the prompt tokens before the generation when stdin is not a tty; the
  # generation itself is what follows the last prompt echo — take the text after the final prompt line
  REF=$(awk -v p="$TAG/$name.prompt" 'BEGIN{ while ((getline l < p) > 0) n++ } { print }' "$TAG/$name.ref.raw" | tail -n +"$(( $(wc -l < "$TAG/$name.prompt") + 1 ))")
  printf '%s' "$REF" > "$TAG/$name.ref.txt"
  NATIVE=$(cat "$TAG/$name.native.txt")
  # common prefix in characters, and equality
  COMMON=$(awk -v a="$NATIVE" -v b="$REF" 'BEGIN { n = length(a) < length(b) ? length(a) : length(b); c = 0; for (i = 1; i <= n; i++) { if (substr(a, i, 1) == substr(b, i, 1)) c++; else break } print c }')
  EQ=$([ "$NATIVE" = "$REF" ] && echo true || echo false)
  DRAFT=$(grep -c -i "draft\|speculative" "$TAG/$name.ref.err")
  say "$name: native ids $NATIVE_N, reference prompt tokens $TOKN, rc=$rc, common prefix ${COMMON} chars, equal=$EQ, draft/spec lines=$DRAFT"
  jq -n --arg name "$name" --argjson native_n "$NATIVE_N" --argjson tokn "$TOKN" --argjson rc "$rc" --argjson common "$COMMON" --argjson eq "$EQ" --argjson draft "$DRAFT" \
     --arg native "$NATIVE" --arg ref "$REF" --arg prompt_tokens "$(jq -r ".runs[$i].prompt_tokens // empty" "$PARITY")" \
     '{name: $name, native_ids: $native_n, native_prompt_tokens: $prompt_tokens, reference_prompt_tokens: $tokn, reference_rc: $rc, common_prefix_chars: $common, equal_text: $eq, reference_draft_lines: $draft, native_text: $native, reference_text: $ref}' >> "$TAG/parity.jsonl"
done
cat "$TAG/parity.jsonl" | cut -c1-600
cp -- "$TAG"/* "$ITEM523_WORK/bonsai-native/" 2>/dev/null
say "##### done: $TAG"
