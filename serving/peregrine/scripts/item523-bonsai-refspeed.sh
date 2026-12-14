#!/bin/bash
# item523 — the REFERENCE rows at the matched prompts: the PrismML llama.cpp reference runtime's
# non-server `llama-completion` (a labelled reference, never the native row and never a
# denominator) — greedy, the SAME post-template prompt texts the native bench wrote to its
# --parity file, a fresh process per request (no prompt reuse), 128-token cap, the runtime's own
# fit choosing the layers, MTP OFF and MTP ON (--spec-type draft-mtp, where the build accepts it)
# as separate rows. Timings are the runtime's own "prompt eval" / "eval" lines.
# (`llama-server` is not used: on the benchmark host a listening llama-server of this build exits
# about four seconds after start with status 143 (SIGTERM), on CPU or GPU, in or out of the item
# lease; the cause was not established and is not worked around. The completion tool runs like its
# perplexity and quantize tools do.)
#   item523-bonsai-refspeed.sh <parity-256.json> <parity-2048.json> [repeats=2] [ctx=2560]
# Environment: ITEM523_PRISM (required), ITEM523_SOURCE (required), ITEM523_VARIANT, ITEM523_RUN,
# ITEM523_WORK (receipts).
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
set -u
umask 077
: "${ITEM523_PRISM:?ITEM523_PRISM must name the reference runtime directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the GGUF directory}"
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
VARIANT=${ITEM523_VARIANT:-Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf}
GGUF=$ITEM523_SOURCE/$VARIANT
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
P256=${1:?parity json with the ~256 prompt}; P2048=${2:?parity json with the ~2K prompt}; REPEAT=${3:-2}; CTX=${4:-2560}
command -v jq >/dev/null || { echo "jq is needed"; exit 65; }
TAG=$RUN/refspeed-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$TAG" "$ITEM523_WORK/bonsai-native"
LOG=$TAG/refspeed.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
VF=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
say "##### reference rows: $($ITEM523_PRISM/llama-cli --version 2>&1 | sed -n 2p) on $VARIANT; llama-completion, a fresh process per request, ctx $CTX, layers by the runtime's own fit, vram free $VF MiB"
jq -r '.runs[] | select(.name=="ctx256") | .prompt' "$P256" > "$TAG/ctx256.prompt"
jq -r '.runs[] | select(.name=="ctx2048") | .prompt' "$P2048" > "$TAG/ctx2048.prompt"
say "prompts: ctx256 $(wc -c < "$TAG/ctx256.prompt") bytes, ctx2048 $(wc -c < "$TAG/ctx2048.prompt") bytes"
: > "$TAG/rows.jsonl"
( while true; do echo "$(date -u +%T) $(nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader)"; sleep 0.5; done ) > "$TAG/vram.txt" & VS=$!
trap 'kill $VS 2>/dev/null' EXIT

row() { # row <mode> <name> [extra runtime args...]
  local mode=$1 name=$2; shift 2
  local rep out rc pe ev acc off
  for rep in $(seq 1 "$REPEAT"); do
    out="$TAG/$name.$mode.$rep"
    t0=$(date +%s.%N)
    "$ITEM523_PRISM/llama-completion" -m "$GGUF" -f "$TAG/$name.prompt" -n 128 --temp 0 -no-cnv -c "$CTX" --fit-ctx 2304 -t 8 -lv 4 "$@" > "$out.txt" 2> "$out.err"
    rc=$?
    t1=$(date +%s.%N)
    # the runtime's own timing lines (nats of stderr): prompt eval / eval / speculative accepts
    pe=$(grep -o -E "prompt eval time += +[0-9.]+ ms / +[0-9]+ tokens.*" "$out.err" | tail -1)
    ev=$(grep -o -E "eval time += +[0-9.]+ ms / +[0-9]+ runs.*" "$out.err" | tail -1)
    acc=$(grep -o -E "n_draft, n_predict, n_drafted, n_accept, accept *=.*" "$out.err" | tail -1)
    off=$(grep -m1 -o -i -E "offload(ed|ing)? +[0-9]+(/| repeating)?[^|]*layers to GPU|offloaded +[0-9]+/[0-9]+ layers" "$out.err" | tr -s ' ')
    jq -n --arg mode "$mode" --arg name "$name" --argjson rep "$rep" --argjson rc "$rc" \
      --argjson wall "$(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.1f", b-a}')" --arg offload "$off" --arg prompt_eval "$pe" --arg eval "$ev" --arg accepts "$acc" \
      --argjson out_bytes "$(wc -c < "$out.txt")" \
      '{kind: "reference_row", runtime: "PrismML llama.cpp reference (llama-completion)", mode: $mode, name: $name, repeat: $rep, rc: $rc, wall_s: $wall, offload: $offload,
        prompt_eval: $prompt_eval, eval: $eval, accepts: $accepts, text_bytes: $out_bytes}' >> "$TAG/rows.jsonl"
    tail -1 "$TAG/rows.jsonl" | cut -c1-400
    [ $rc -eq 0 ] || { say "rc=$rc:"; tail -4 "$out.err" | cut -c1-200; }
  done
}

say "== MTP OFF (no speculation)"
row mtp-off ctx256
row mtp-off ctx2048
say "== MTP ON (--spec-type draft-mtp), separate rows"
if row mtp-on ctx256 --spec-type draft-mtp; then :; fi
if grep -q '"rc": 0' <(grep '"mode":"mtp-on"' "$TAG/rows.jsonl"); then
  row mtp-on ctx2048 --spec-type draft-mtp
else
  say "MTP ON: llama-completion in this build did not accept --spec-type draft-mtp (see the row's stderr); the speculative row exists on the reference runtime only through its server, which exits about four seconds after start on this host (status 143)"
fi
kill $VS 2>/dev/null; wait $VS 2>/dev/null
say "vram during the rows: peak used $(awk '{if ($2+0 > m) m = $2+0} END {print m}' "$TAG/vram.txt") MiB, min free $(awk 'NR==1 || $3+0 < m {m = $3+0} END {print m}' "$TAG/vram.txt") MiB, max temp $(awk '{if ($4+0 > m) m = $4+0} END {print m}' "$TAG/vram.txt") C ($(wc -l < "$TAG/vram.txt") samples)"
cp -r "$TAG" "$ITEM523_WORK/bonsai-native/" 2>/dev/null
say "##### done: $TAG"
