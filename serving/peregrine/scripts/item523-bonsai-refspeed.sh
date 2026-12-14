#!/bin/bash
# item523 — the REFERENCE speed rows at the matched prompts: the PrismML llama.cpp reference
# runtime (a labelled reference, never the native row and never a denominator) served on a
# loopback port with every layer it can offload, greedy, thinking off, the SAME post-template
# prompt texts the native bench wrote to its --parity file, a fresh prompt each request, 128-token
# cap — MTP OFF and MTP ON (--spec-type draft-mtp) as separate rows. Timings come from the
# server's own response (prompt_ms, predicted_ms, draft counts).
#   item523-bonsai-refspeed.sh <parity-256.json> <parity-2048.json> [repeats=2] [ctx=2560]
# Environment: ITEM523_PRISM (required), ITEM523_SOURCE (required), ITEM523_VARIANT, ITEM523_RUN,
# ITEM523_WORK (receipts), ITEM523_PRISM_PORT (default 8424).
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
PORT=${ITEM523_PRISM_PORT:-8424}
command -v jq >/dev/null || { echo "jq is needed"; exit 65; }
TAG=$RUN/refspeed-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$TAG" "$ITEM523_WORK/bonsai-native"
LOG=$TAG/refspeed.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
VF=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
say "##### reference speed: $($ITEM523_PRISM/llama-cli --version 2>&1 | sed -n 2p) on $VARIANT, loopback 127.0.0.1:$PORT, ctx $CTX, layers by the runtime's own fit, vram free $VF MiB"
if ss -ltnH 2>/dev/null | awk '{print $4}' | grep -q ":$PORT\$"; then say "REFUSED: port $PORT already listening"; exit 75; fi
SS -ltnH 2>/dev/null | awk '{print $4}' | sort > "$TAG/ports-before.txt"
jq -r '.runs[] | select(.name=="ctx256") | .prompt' "$P256" > "$TAG/ctx256.prompt"
jq -r '.runs[] | select(.name=="ctx2048") | .prompt' "$P2048" > "$TAG/ctx2048.prompt"
say "prompts: ctx256 $(wc -c < "$TAG/ctx256.prompt") bytes, ctx2048 $(wc -c < "$TAG/ctx2048.prompt") bytes"

row() { # row <mode> <name>
  local mode=$1 name=$2 rep
  local f="$TAG/$name.prompt"
  for rep in $(seq 1 "$REPEAT"); do
    jq -n --rawfile p "$f" --argjson n 128 '{prompt: $p, n_predict: $n, temperature: 0, cache_prompt: false, special: true, stream: false}' > "$TAG/$name.$mode.$rep.req"
    curl -s --max-time 1800 -o "$TAG/$name.$mode.$rep.resp" -w '%{http_code} %{time_total}' -X POST -H 'Content-Type: application/json' --data-binary "@$TAG/$name.$mode.$rep.req" "http://127.0.0.1:$PORT/completion" > "$TAG/$name.$mode.$rep.status" 2>/dev/null
    jq -c --arg mode "$mode" --arg name "$name" --argjson rep "$rep" --arg status "$(cat "$TAG/$name.$mode.$rep.status")" --arg offload "${NGL:-}" \
      '{kind: "reference_row", mode: $mode, name: $name, repeat: $rep, http: ($status|split(" ")[0]), wall_s: ($status|split(" ")[1]|tonumber), offload: $offload,
        prompt_n: .timings.prompt_n, prompt_ms: .timings.prompt_ms, prefill_tok_s: .timings.prompt_per_second,
        predicted_n: .timings.predicted_n, predicted_ms: .timings.predicted_ms, decode_tok_s: .timings.predicted_per_second,
        draft_n: .timings.draft_n, draft_accepted: .timings.draft_n_accepted, first_visible_ms: null,
        text: (.content|.[0:80])}' < "$TAG/$name.$mode.$rep.resp" >> "$TAG/rows.jsonl" 2>/dev/null
    tail -1 "$TAG/rows.jsonl" | cut -c1-360
  done
}

start_server() { # start_server <mode> [extra args...]
  local mode=$1; shift
  local t0=$SECONDS
  # no -ngl: the reference's own fit logic picks how many of the 65 layers the 7,839 MiB hold
  # (at a user-pinned 99 it refuses: the whole file plus context does not fit); the choice is read
  # back from the log and carried on the row
  "$ITEM523_PRISM/llama-server" -m "$GGUF" -c "$CTX" --fit-ctx 2304 --host 127.0.0.1 --port "$PORT" -t 8 "$@" > "$TAG/server-$mode.log" 2>&1 &
  SRV=$!
  for _ in $(seq 1 300); do
    if curl -s --max-time 3 -o "$TAG/health-$mode.json" "http://127.0.0.1:$PORT/health" 2>/dev/null && jq -e '.status == "ok"' "$TAG/health-$mode.json" >/dev/null 2>&1; then break; fi
    kill -0 "$SRV" 2>/dev/null || break
    sleep 2
  done
  say "server[$mode] pid $SRV up after $((SECONDS - t0))s: $(jq -c '.status' "$TAG/health-$mode.json" 2>/dev/null)"
  grep -E "offloaded .* layers|offloading .* layers|CUDA0 model buffer|CPU model buffer|KV self size|compute buffer|speculative decoding enabled|n_ctx *=|load time|failed to fit" "$TAG/server-$mode.log" | cut -c1-150 | head -12
  NGL=$(grep -m1 -o "offloaded [0-9]*/[0-9]* layers to GPU" "$TAG/server-$mode.log")
  ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o "pid=[0-9]*" | head -1 | cut -d= -f2 > "$TAG/server-$mode.pid"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader | head -1
}
stop_server() { # stop_server <mode>
  local p; p=$(cat "$TAG/server-$1.pid" 2>/dev/null)
  [ -n "$p" ] && kill -TERM "$p" 2>/dev/null && say "SIGTERM -> $p"
  wait "$SRV" 2>/dev/null; sleep 2
  ss -ltnH 2>/dev/null | awk '{print $4}' | grep -q ":$PORT\$" && say "WARN: port $PORT still listening" || say "port $PORT released"
}

NGL=""
: > "$TAG/rows.jsonl"
say "== MTP OFF"
start_server mtp-off
row mtp-off ctx256; row mtp-off ctx2048
stop_server mtp-off
sleep 3
say "== MTP ON (--spec-type draft-mtp)"
start_server mtp-on --spec-type draft-mtp
if [ -s "$TAG/server-mtp-on.pid" ]; then
  row mtp-on ctx256; row mtp-on ctx2048
  stop_server mtp-on
else
  say "MTP ON server did not come up:"; tail -5 "$TAG/server-mtp-on.log" | cut -c1-200
fi
ss -ltnH 2>/dev/null | awk '{print $4}' | sort > "$TAG/ports-after.txt"
diff "$TAG/ports-before.txt" "$TAG/ports-after.txt" > /dev/null && say "listener set identical before/after" || say "WARN: listener set differs"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1
cp -- "$TAG"/* "$ITEM523_WORK/bonsai-native/" 2>/dev/null
say "##### done: $TAG"
