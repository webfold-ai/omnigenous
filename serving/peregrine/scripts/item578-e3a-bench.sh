#!/bin/bash
# item578 — the E3a pass (Orca item 578): the peregrine bench (every arm from ONE load) and the
# llama.cpp reference arms beside it on the same GGUF files, under the item lease, with the memory,
# VRAM and load-average samplers beside every row. Operately
# e3a-auto-sized-prefill-on-FwXqs1bfcWKmtYR6ZoGYpJ (Orca item 578).
#
#   item578-e3a-bench.sh <n_prompt[,n_prompt2]> <n_gen> <ctx> <repeat> [--arms seq,16,32,64,auto]
#                                      [--prompts all|arithmetic,format,coding] [--llama L1,L2,L3|none]
#
# L1 = the runtime's own defaults (b 2048, ub 512, layers auto-fit); L2 = -b 512 -ub 512 (the
# pre-registration's "default"); L3 = -b 8192 -ub 8192. The llama.cpp arms are a label, never a
# row of ours: the client posts the SAME rendered prompts the peregrine bench wrote (--pin) as raw
# completions, greedy, no prompt reuse. One server at a time, loopback only, SIGTERM at the end.
# Refuses to start while aeneas or qsa_field is on the box (the pass needs the box alone).
# Environment: ITEM578_WORK (required), ITEM578_BIN (the bench binary), ITEM578_GGUF (part 1),
# ITEM578_RUNTIME (the llama.cpp directory), ITEM578_LEASE (the item lease file), ITEM578_PORT
# (default 18478), ITEM578_LLAMA_NGL (default: the runtime's auto-fit).
set -u
umask 077
: "${ITEM578_WORK:?ITEM578_WORK must name the private work directory}"
: "${ITEM578_BIN:?ITEM578_BIN must name the qwen4_e3a_bench binary}"
: "${ITEM578_GGUF:?ITEM578_GGUF must name the first GGUF of the model}"
: "${ITEM578_RUNTIME:?ITEM578_RUNTIME must name the llama.cpp directory}"
: "${ITEM578_LEASE:?ITEM578_LEASE must name the item lease file}"
HERE=$(cd "$(dirname "$0")" && pwd)
NP=${1:-2048,8192}; NG=${2:-128}; CTX=${3:-12288}; REPEAT=${4:-3}
ARMS=seq,16,32,64,auto; PROMPTS=all; LLAMA=L1,L2,L3
while [ $# -gt 4 ]; do a=$5; shift; case "$a" in
  --arms) ARMS=$5; shift ;; --prompts) PROMPTS=$5; shift ;;
  --llama) LLAMA=$5; shift ;; *) echo "unknown flag $a" >&2; exit 64 ;;
esac; done
PORT=${ITEM578_PORT:-18478}
NGL=${ITEM578_LLAMA_NGL:-}
TAG=$ITEM578_WORK/run/e3a-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$TAG"
LOG=$TAG/pass.log
exec >>"$LOG" 2>&1
at() { date -u +%FT%TZ; }
say() { echo "$(at) $*"; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }
say "##### E3a pass: np=$NP n_gen=$NG ctx=$CTX repeat=$REPEAT arms=$ARMS prompts=$PROMPTS llama=$LLAMA"
say "gguf=$ITEM578_GGUF bin=$ITEM578_BIN runtime=$ITEM578_RUNTIME tag=$TAG"
# ── the box alone: the pass refuses beside another heavy job ────────────────────────────────
OTHER=$(ps -eo pid,args | grep -E "aeneas|qsa_field" | grep -v grep | cut -c1-120)
if [ -n "$OTHER" ] && [ "${ITEM578_SMOKE:-0}" != 1 ]; then say "REFUSED: another job is on the box:"; echo "$OTHER"; echo "REFUSED-OTHER-JOB" > "$TAG/REFUSED"; exit 75; fi
if [ -n "$OTHER" ]; then say "SMOKE: another job is on the box (tolerated under ITEM578_SMOKE=1; the load average rides every row):"; echo "$OTHER"; echo "SMOKE-OTHER-JOB" > "$TAG/SMOKE"; fi
[ -x "$ITEM578_BIN" ] || { say "no binary at $ITEM578_BIN"; exit 66; }
[ -e "$ITEM578_GGUF" ] || { say "no GGUF at $ITEM578_GGUF"; exit 66; }
SRV=$ITEM578_RUNTIME/llama-server
[ -x "$SRV" ] || { say "no llama-server in $ITEM578_RUNTIME"; exit 66; }
exec 9>"$ITEM578_LEASE"
if ! flock -n 9; then say "LEASE-BUSY: the item lease is held by another job — one job at a time"; echo "LEASE-BUSY" > "$TAG/REFUSED"; exit 75; fi
A=$(avail); D=$(df -Pm / | awk 'NR==2 {print $4}')
# admission: the lease's bench floor (13,500 MiB) on a quiet box; a smoke beside another job needs
# the 35B load's measured 23.95 GiB peak RSS to fit with the floor to spare, so 30,000 MiB there
ADM=13500; [ "${ITEM578_SMOKE:-0}" = 1 ] && ADM=30000
if [ "$A" -lt "$ADM" ] || [ "$D" -lt 6200 ]; then say "ADMISSION-REFUSED: MemAvailable $A MiB (need $ADM), root $D MiB (need 6200)"; echo "ADMISSION-REFUSED" > "$TAG/REFUSED"; exit 73; fi
say "lease taken: mem $A MiB, root $D MiB, vram free $(vfree) MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
# ── the samplers: memory and disk every 2 s, the card every 1 s ──────────────────────────────
( while true; do echo "$(at) mem_mib=$(avail) root_mib=$(df -Pm / | awk 'NR==2 {print $4}') shm_mib=$(df -Pm /dev/shm | awk 'NR==2 {print $4}') load=$(cut -d' ' -f1-3 /proc/loadavg)"; sleep 2; done ) > "$TAG/mem.log" & SP2=$!
( while true; do echo "$(at) $(nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader 2>/dev/null)"; sleep 1; done ) > "$TAG/vram.log" & SP1=$!
cleanup() {
  kill $SP1 $SP2 2>/dev/null; wait $SP1 $SP2 2>/dev/null
  [ -n "${SRVPID:-}" ] && kill "$SRVPID" 2>/dev/null && wait "$SRVPID" 2>/dev/null
  say "##### pass end: mem $(avail) MiB, root $(df -Pm / | awk 'NR==2 {print $4}') MiB, vram used peak $(awk -F', ' '{gsub(/ MiB/,"",$1); if ($1+0 > m) m=$1+0} END {print m}' "$TAG/vram.log") MiB"
}
trap cleanup EXIT
# ── ours: every arm from ONE load ───────────────────────────────────────────────────────────
say "== peregrine: arms $ARMS, prompts $PROMPTS, np $NP, n_gen $NG, ctx $CTX, repeat $REPEAT"
unset SERVEFOLD_CHUNKED_PREFILL SERVEFOLD_PREFILL_ROWS SERVEFOLD_GPU SERVEFOLD_GPU_PREFILL SERVEFOLD_VRAM_POOL SERVEFOLD_MOE_TIERS
( while true; do echo "$(at) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_mib=$(avail)"; sleep 5; done ) > "$TAG/peregrine.load" & SP3=$!
nice -n 5 "$ITEM578_BIN" "$ITEM578_GGUF" "$NP" "$NG" "$CTX" --arms "$ARMS" --repeat "$REPEAT" --prompts "$PROMPTS" --pin "$TAG/prompts.json" > "$TAG/peregrine.rows.jsonl" 2> "$TAG/peregrine.stderr"
PRC=$?; kill $SP3 2>/dev/null; wait $SP3 2>/dev/null
say "peregrine rc=$PRC rows=$(grep -c '"kind":"row"' "$TAG/peregrine.rows.jsonl") pins ok $(grep -o '"pins_ok":[0-9]*' "$TAG/peregrine.rows.jsonl" | tail -1) of $(grep -o '"pins_all":[0-9]*' "$TAG/peregrine.rows.jsonl" | tail -1)"
grep '"kind":"load"' "$TAG/peregrine.rows.jsonl" | cut -c1-600
[ "$PRC" -eq 0 ] || say "peregrine bench did not finish (rc $PRC) — the rows it wrote are kept"
# ── llama.cpp beside: the same prompts, raw completions, one server at a time ───────────────
for arm in ${LLAMA//,/ }; do
  case "$arm" in
    L1) ARGS=() ;;
    L2) ARGS=(-b 512 -ub 512) ;;
    L3) ARGS=(-b 8192 -ub 8192) ;;
    none) continue ;;
    *) say "unknown llama arm $arm"; continue ;;
  esac
  [ -n "$NGL" ] && ARGS+=(-ngl "$NGL")
  say "== llama.cpp $arm: ${ARGS[*]:-<defaults>} (ngl ${NGL:-auto}), port $PORT"
  ( cd "$TAG" && "$SRV" -m "$ITEM578_GGUF" -c "$CTX" -np 1 --host 127.0.0.1 --port "$PORT" "${ARGS[@]}" > "$TAG/llama-$arm.server.log" 2>&1 ) &
  SRVPID=$!
  up=0
  for _ in $(seq 1 360); do
    if curl -s --max-time 5 -o "$TAG/llama-$arm.health.json" "http://127.0.0.1:$PORT/health" 2>/dev/null; then up=1; break; fi
    kill -0 "$SRVPID" 2>/dev/null || break
    sleep 2
  done
  if [ "$up" != 1 ]; then
    say "llama.cpp $arm: server did not come up — kept the log"; tail -5 "$TAG/llama-$arm.server.log" | cut -c1-200
  else
    say "llama.cpp $arm: up (health $(cat "$TAG/llama-$arm.health.json" 2>/dev/null | cut -c1-80)), vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB used"
    curl -s --max-time 20 "http://127.0.0.1:$PORT/props" > "$TAG/llama-$arm.props.json" 2>/dev/null
    python3 "$HERE/item578-llamacpp-client.py" --port "$PORT" --prompts "$TAG/prompts.json" --repeat "$REPEAT" --n "$NG" --label "$arm" --out "$TAG/llama-$arm.rows.jsonl"
    say "llama.cpp $arm: rows $(grep -c '"kind":"row"' "$TAG/llama-$arm.rows.jsonl") errors $(grep -c '"error"' "$TAG/llama-$arm.rows.jsonl")"
    grep '"kind":"row"' "$TAG/llama-$arm.rows.jsonl" | python3 -c '
import sys, json
for l in sys.stdin:
    r = json.loads(l)
    if "error" in r: print("   ", r["name"], "rep", r["repeat"], "ERROR", r["error"][:100]); continue
    print("   ", r["name"], "rep", r["repeat"], "prompt_n", r["prompt_tokens_server"], "ttft_ms", r["ttft_ms"], "prefill tok/s", r["prefill_tok_s"], "server pp", r["prompt_per_second_server"], "tg", r["predicted_per_second_server"], "out", r["out_tokens"], "stop", r["stop_type"], "load", r["load1_before"])
'
  fi
  kill "$SRVPID" 2>/dev/null; wait "$SRVPID" 2>/dev/null; SRVPID=
  say "llama.cpp $arm: server stopped rc=$?; vram free $(vfree) MiB"
done
say "== table"
python3 "$HERE/item578-e3a-table.py" --run "$TAG" > "$TAG/TABLE.md" 2> "$TAG/table.err" || { say "table rc=$? — see table.err"; tail -5 "$TAG/table.err"; }
cat "$TAG/TABLE.md" 2>/dev/null | head -80
echo "$TAG" > "$ITEM578_WORK/run/LAST"
