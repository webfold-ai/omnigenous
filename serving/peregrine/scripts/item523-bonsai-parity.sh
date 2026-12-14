#!/bin/bash
# item523 — the reference-runtime parity control for the native Bonsai path. For every prompt the
# bench wrote to its --parity file: continue it greedily with the PrismML llama.cpp REFERENCE
# runtime's non-server completion tool (a fresh process per prompt, no speculation, the SAME GGUF,
# the runtime's own fit for the layers), then compare with the native text — equality and common
# prefix — and record the reference's own token counts and timings. The reference is a labelled
# control, never a speed denominator.
#   item523-bonsai-parity.sh <parity.json> [n=128] [ctx=2560]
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
PARITY=${1:?parity.json}; N=${2:-128}; CTX=${3:-2560}
command -v jq >/dev/null || { echo "jq is needed"; exit 65; }
TAG=$RUN/parity-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$TAG" "$ITEM523_WORK/bonsai-native"
LOG=$TAG/parity.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
say "##### parity: reference $($ITEM523_PRISM/llama-cli --version 2>&1 | sed -n 2p), llama-completion -no-cnv -sp, a fresh process per prompt, n=$N ctx=$CTX, on $VARIANT"
say "native carrier $(jq -r .carrier "$PARITY"); runs: $(jq '.runs | length' "$PARITY") from $PARITY"
# the generated text is what follows the echoed prompt on stdout; the echo carries the special
# tokens (-sp) and the generation ends with the end-of-turn token, which is stripped
extract() { python3 - "$1" "$2" <<'PY'
import sys
out = open(sys.argv[1], encoding='utf-8', errors='replace').read()
# the generation is what follows the generation prompt and precedes the end-of-turn token
marker = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
i = out.find(marker)
gen = out[i + len(marker):] if i >= 0 else ''
j = gen.find('<|im_end|>')
if j >= 0:
    gen = gen[:j]
sys.stdout.write(gen.rstrip('\n'))
PY
}
NRUNS=$(jq '.runs | length' "$PARITY")
for i in $(seq 0 $((NRUNS - 1))); do
  name=$(jq -r ".runs[$i].name" "$PARITY")
  jq -r ".runs[$i].prompt" "$PARITY" > "$TAG/$name.prompt"
  jq -r ".runs[$i].out_text_full // .runs[$i].answer_visible // \"\"" "$PARITY" > "$TAG/$name.native.txt"
  NATIVE=$(cat "$TAG/$name.native.txt")
  NATIVE_N=$(jq -r "(.runs[$i].out_ids | if type == \"string\" then fromjson else . end) | length" "$PARITY" 2>/dev/null || echo 0)
  "$ITEM523_PRISM/llama-completion" -m "$GGUF" -f "$TAG/$name.prompt" -n "$N" --temp 0 -no-cnv -sp -c "$CTX" --fit-ctx 256 -t 8 > "$TAG/$name.ref.raw" 2> "$TAG/$name.ref.err"
  rc=$?
  # the reference's own prompt token count, from its timing line (its tokenizing tool prints no
  # ids in this build; the count it evaluated is the count that matters)
  TOKN=$(grep -o -E "prompt eval time += +[0-9.]+ ms / +[0-9]+ tokens" "$TAG/$name.ref.err" | tail -1 | grep -o -E "[0-9]+ tokens" | grep -o -E "^[0-9]+")
  extract "$TAG/$name.ref.raw" "$TAG/$name.prompt" > "$TAG/$name.ref.txt"
  REF=$(cat "$TAG/$name.ref.txt")
  EV=$(grep -o -E "eval time += +[0-9.]+ ms / +[0-9]+ runs" "$TAG/$name.ref.err" | tail -1 | grep -o -E "[0-9]+ runs")
  COMMON=$(awk -v a="$NATIVE" -v b="$REF" 'BEGIN { n = length(a) < length(b) ? length(a) : length(b); c = 0; for (i = 1; i <= n; i++) { if (substr(a, i, 1) == substr(b, i, 1)) c++; else break } print c }')
  EQ=$([ "$NATIVE" = "$REF" ] && echo true || echo false)
  say "$name: native ids $NATIVE_N, reference prompt tokens $TOKN (native $(jq -r ".runs[$i].prompt_tokens // empty" "$PARITY")), reference rc=$rc ($EV), common prefix ${COMMON} chars of $(wc -c < "$TAG/$name.native.txt"), equal=$EQ"
  jq -n --arg name "$name" --argjson native_n "$NATIVE_N" --argjson tokn "$TOKN" --argjson rc "$rc" --argjson common "$COMMON" --argjson eq "$EQ" --arg ev "$EV" \
     --arg native "$NATIVE" --arg ref "$REF" --arg native_pt "$(jq -r ".runs[$i].prompt_tokens // empty" "$PARITY")" \
     '{name: $name, native_ids: $native_n, native_prompt_tokens: $native_pt, reference_prompt_tokens: $tokn, reference_rc: $rc, reference_runs: $ev, common_prefix_chars: $common, equal_text: $eq, native_text: $native, reference_text: $ref}' >> "$TAG/parity.jsonl"
done
jq -c '{name, native_ids, reference_prompt_tokens, native_prompt_tokens, reference_rc, reference_runs, common_prefix_chars, equal_text}' "$TAG/parity.jsonl"
# every run keeps its own directory: a later run must not overwrite an earlier receipt
cp -r "$TAG" "$ITEM523_WORK/bonsai-native/" 2>/dev/null
say "##### done: $TAG"
