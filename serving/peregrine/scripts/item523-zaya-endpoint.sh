#!/bin/bash
# item523 — prove the ZAYA arm on a bounded loopback listener, under the item lease.
# Operately: benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
#
#   item523-zaya-endpoint.sh cpu|gpu [PORT=8423] [CTX=1024]
#
# The server process IS the lease job (`serve`: one slot, nice, floors, a 30-minute wall), so only
# this script's light curl probes run outside the lease. Sequence: listening ports before → start →
# wait for /health → health, models, the three scored prompts under each mechanism (EOS, a stop
# sequence, JSON mode), a raw completion, the refusals, a concurrent second request (503) →
# listening ports while up → SIGTERM to the server pid only → port released → score the saved
# bodies with the bench's own expected outputs. Every request and response body is kept.
#
# Environment: ITEM523_WORK (required), ITEM523_SOURCE (required), ITEM523_BIN, ITEM523_RUN.
set -u
umask 077
REV=67d34da515b30409ee8daa67c3605c4402d03f6f
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the checkpoint (tokenizer) directory}"
export ZAYA_TOKENIZER_DIR=$ITEM523_SOURCE
OUT=$ITEM523_WORK/zaya-native/artifact/zaya1-8B-$REV-q4.zq4
BIN=${ITEM523_BIN:-$ITEM523_WORK/target/release/examples/zaya1}
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
HERE=$(cd "$(dirname "$0")" && pwd)
BACKEND=${1:-cpu}; PORT=${2:-8423}; CTX=${3:-1024}
D=$RUN/endpoint-$BACKEND-$(date -u +%Y%m%dT%H%M%SZ)
RECEIPTS=$ITEM523_WORK/zaya-native/endpoint
mkdir -p "$D" "$RECEIPTS"
LOG=$D/endpoint.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
listeners() { ss -ltnH 2>/dev/null | awk '{print $4}' | sort; }
say() { echo "$(at) $*"; }
req() {
  # req <label> <method> <path> [body-file]
  local label=$1 method=$2 path=$3 body=${4:-}
  local args=(--silent --show-error --max-time 900 -o "$D/$label.resp" -w '%{http_code} %{time_total}' -X "$method" -H 'Content-Type: application/json')
  [ -n "$body" ] && args+=(--data-binary "@$body")
  local out
  out=$(curl "${args[@]}" "http://127.0.0.1:$PORT$path" 2>"$D/$label.err") || out="000 ${out}"
  say "$label -> $out"
  echo "$out" > "$D/$label.status"
}
body() { # body <label> <mkreq args...>
  local label=$1; shift
  "$BIN" mkreq "$@" > "$D/$label.req" || { say "mkreq $label failed"; exit 65; }
}
say "##### endpoint $BACKEND on 127.0.0.1:$PORT (ctx $CTX): artifact $(stat -c %s -- "$OUT") bytes"
[ -x "$BIN" ] || { say "no binary at $BIN"; exit 66; }
[ -e "$OUT" ] || { say "no artifact at $OUT"; exit 66; }
if listeners | grep -q ":$PORT\$"; then say "REFUSED: port $PORT is already listening"; exit 75; fi
listeners > "$D/ports-before.txt"
# ---- start: the server is the leased job ---------------------------------------------------------
( "$HERE/item523-lease.sh" serve -- "$BIN" serve "$OUT" --backend "$BACKEND" --addr "127.0.0.1:$PORT" --ctx "$CTX" --max 128 --tok "$ITEM523_SOURCE" ) > "$D/server.log" 2>&1 &
LEASE=$!
say "lease pid $LEASE; waiting for /health (the artifact is hashed and loaded first)"
up=0
for _ in $(seq 1 180); do
  if curl -s --max-time 5 -o "$D/health-wait.resp" "http://127.0.0.1:$PORT/health" 2>/dev/null; then up=1; break; fi
  kill -0 "$LEASE" 2>/dev/null || break
  sleep 2
done
[ $up -eq 1 ] || { say "server did not come up:"; tail -20 "$D/server.log"; listeners > "$D/ports-after.txt"; exit 70; }
SRV=$(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
say "up: server pid ${SRV:-unknown}; $(grep -m1 'zaya1 serving' "$D/server.log" | cut -c1-240)"
# ---- probes ---------------------------------------------------------------------------------------
req health GET /health
req models GET /v1/models
req noroute GET /nope
for name in arithmetic format coding; do
  body "$BACKEND-eos-$name" --name "$name"
  req "$BACKEND-eos-$name" POST /v1/chat/completions "$D/$BACKEND-eos-$name.req"
done
for name in arithmetic format coding; do
  body "$BACKEND-stop-$name" --name "$name" --stop $'\n```'
  req "$BACKEND-stop-$name" POST /v1/chat/completions "$D/$BACKEND-stop-$name.req"
done
for name in arithmetic format coding; do
  body "$BACKEND-json-$name" --name "$name" --json-mode
  req "$BACKEND-json-$name" POST /v1/chat/completions "$D/$BACKEND-json-$name.req"
done
# a strict-JSON request that says so in the system turn too, and a raw completion
body strict-arithmetic --name arithmetic --json-mode --system 'Answer with one JSON object only.'
req strict-arithmetic POST /v1/chat/completions "$D/strict-arithmetic.req"
printf '{"prompt":"<bos>The capital of France is","max_tokens":16}' > "$D/raw.req"
req raw POST /v1/completions "$D/raw.req"
# refusals, by name
printf '{"messages":[{"role":"user","content":"hi"}],"stream":true}' > "$D/refuse-stream.req"
req refuse-stream POST /v1/chat/completions "$D/refuse-stream.req"
printf '{"messages":[{"role":"user","content":"hi"}],"temperature":0.7}' > "$D/refuse-temperature.req"
req refuse-temperature POST /v1/chat/completions "$D/refuse-temperature.req"
printf '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}' > "$D/refuse-image.req"
req refuse-image POST /v1/chat/completions "$D/refuse-image.req"
printf '{"prompt":"x","max_tokens":4096}' > "$D/refuse-cap.req"
req refuse-cap POST /v1/completions "$D/refuse-cap.req"
printf '{"prompt":"x","tools":[]}' > "$D/refuse-tools.req"
req refuse-tools POST /v1/completions "$D/refuse-tools.req"
# one slot: a second request while the first computes is 503, never queued
body slot-a --name coding --max 128
body slot-b --name coding --max 128
curl -s --max-time 600 -o "$D/slot-a.resp" -X POST -H 'Content-Type: application/json' --data-binary "@$D/slot-a.req" "http://127.0.0.1:$PORT/v1/chat/completions" 2>/dev/null &
PA=$!
sleep 1.5
req slot-b POST /v1/chat/completions "$D/slot-b.req"
wait "$PA"; say "slot-a done ($(stat -c %s -- "$D/slot-a.resp") bytes)"
req health-after GET /health
listeners > "$D/ports-while-up.txt"
grep -q "^127.0.0.1:$PORT\$" "$D/ports-while-up.txt" && say "listening on 127.0.0.1:$PORT only" || say "WARN: 127.0.0.1:$PORT not in the listener list"
grep -q "^0\.0\.0\.0:$PORT\$" "$D/ports-while-up.txt" && say "WARN: wildcard bind present"
# ---- stop: the server pid only ---------------------------------------------------------------------
if [ -n "${SRV:-}" ]; then kill -TERM "$SRV" 2>/dev/null; say "SIGTERM -> $SRV"; fi
for _ in $(seq 1 30); do kill -0 "$LEASE" 2>/dev/null || break; sleep 1; done
kill -0 "$LEASE" 2>/dev/null && say "WARN: lease still held after 30 s"
wait "$LEASE" 2>/dev/null; say "lease job rc=$?"
listeners > "$D/ports-after.txt"
if listeners | grep -q ":$PORT\$"; then say "WARN: port $PORT still listening"; else say "port $PORT released"; fi
grep -E "lease (taken|released)" "$D/server.log" | cut -c1-200
# ---- score with the bench's own expectations --------------------------------------------------------
"$BIN" score --dir "$D" > "$D/scored.jsonl" 2> "$D/score.err"
cat "$D/scored.jsonl" | cut -c1-400
cp -- "$D"/*.req "$D"/*.resp "$D"/*.status "$D"/ports-*.txt "$D"/server.log "$D"/scored.jsonl "$RECEIPTS/" 2>/dev/null
say "##### done: receipts $D (copied to $RECEIPTS)"
