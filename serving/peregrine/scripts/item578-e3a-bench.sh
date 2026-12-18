#!/bin/bash
# item578 — the E3a pass (Orca item 578): the peregrine bench (every arm from ONE load) and the
# llama.cpp reference arms beside it on the same GGUF files, under the item lease, with the memory,
# VRAM and load-average samplers beside every row. Operately
# e3a-auto-sized-prefill-on-FwXqs1bfcWKmtYR6ZoGYpJ (Orca item 578).
#
#   item578-e3a-bench.sh <n_prompt[,n_prompt2]> <n_gen> <ctx> <repeat> [--arms seq,16,32,64,auto]
#                                      [--prompts all|arithmetic,format,coding] [--llama L1,L2,L3|none]
#   ITEM578_CHAIN=device runs the qwen4exp DEVICE chain (Orca item 578: SERVEFOLD_GPU=1, the bench's
#   --device; the card must have 4,000 MiB free at admission); unset = the CPU control chain.
#
# THE KV SWEEP (Orca item 579, E3b; Operately e3b-int8-kv-resident-on-Hbjk37Q3qq7POwEvM0AV8u):
#   ITEM578_CHAIN=device ITEM578_KV_ARMS=full,half,quarter,floor runs the peregrine bench ONCE PER
#   KV ARM (the tier changes the context's recorded segments, so one load serves one arm; every
#   load gated at ITEM579_LOAD_GATE_MIB, default 42,000 MiB of MemAvailable, refused — never waited
#   on, never killed — with the reading logged), rows in peregrine-<arm>.rows.jsonl, every non-full
#   arm pinned against the full arm's rows (--kv-ref), the two-backends capture (--two-backends
#   ITEM579_TWO_BACKENDS, default 3,39:2047) on the full arm, the prefill dial ITEM579_PREFILL
#   (default seq: main's served device default — the control is the incumbent). The 900-second
#   hand-off rule (ITEM579_HANDOFF=1): the first time the lease is seen free it is left free for
#   900 s and the wait logged, then taken; the pass notes it once (run/HANDOFF-DONE).
#
# L1 = the runtime's own defaults (b 2048, ub 512, layers auto-fit); L2 = -b 512 -ub 512 (the
# pre-registration's "default"); L3 = -b 8192 -ub 8192. The llama.cpp arms are a label, never a
# row of ours: the client posts the SAME rendered prompts the peregrine bench wrote (--pin) as raw
# completions, greedy, no prompt reuse. One server at a time, loopback only, SIGTERM at the end.
# Runs beside the other lanes (owner ruling: the build box is a dedicated test machine): the other
# heavy jobs present are recorded per row and in the samplers, never waited on; a load that would
# not fit (MemAvailable under 30,000 MiB before it) waits for the lease and says so.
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
KV_ARMS=${ITEM578_KV_ARMS:-}
KV_PREFILL=${ITEM579_PREFILL:-seq}
KV_TWO=${ITEM579_TWO_BACKENDS:-3,39:2047}
LOAD_GATE_MIB=${ITEM579_LOAD_GATE_MIB:-42000}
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
# ── beside the others (owner ruling: the build box is a dedicated test machine; lanes run beside
#    each other): the other heavy jobs are RECORDED, never waited on — per row by the bench, and
#    here every 15 s with the resident size, for the table's statement ──────────────────────
others() { ps -eo pid,rss,comm | grep -E "aeneas|qsa_field|prompt_stage_peaks|llama-server|bonsai25_bench|zaya1|qwen4_serve|cargo|rustc" | awk '{printf "%s:%s:%dMiB ", $3, $1, $2/1024}'; }
OTHER=$(others)
if [ -n "$OTHER" ]; then say "beside: $OTHER"; echo "$OTHER" > "$TAG/BESIDE"; fi
[ -x "$ITEM578_BIN" ] || { say "no binary at $ITEM578_BIN"; exit 66; }
[ -e "$ITEM578_GGUF" ] || { say "no GGUF at $ITEM578_GGUF"; exit 66; }
SRV=$ITEM578_RUNTIME/llama-server
[ -x "$SRV" ] || { say "no llama-server in $ITEM578_RUNTIME"; exit 66; }
# ── the 900-second hand-off rule (item 579): the FIRST time this lane sees the lease free it leaves
#    it free for 900 s so another lane can take it, and logs the wait; then it takes it ─────────
if [ "${ITEM579_HANDOFF:-0}" = 1 ] && [ ! -e "$ITEM578_WORK/run/HANDOFF-DONE" ]; then
  exec 9>"$ITEM578_LEASE"
  if flock -n 9; then
    flock -u 9
    say "HAND-OFF: the lease was free at $(at) — left free for 900 s per the hand-off rule"
    sleep 900
    say "HAND-OFF: the 900 s are over at $(at) — taking the lease now (first seen free: the 900 s wait is logged above)"
    mkdir -p "$ITEM578_WORK/run"; date -u +%FT%TZ > "$ITEM578_WORK/run/HANDOFF-DONE"
  else
    flock -u 9 2>/dev/null || true
    say "HAND-OFF: the lease was BUSY at $(at) — nothing to hand off; the rule applies to a free lease"
  fi
fi
# ITEM578_LEASE_WAIT=<s>: block on the lease for up to that long instead of refusing at once
# (item 579's queue: one waiter among the lanes', never forced; the 900 s hand-off above still
# governs a lease first seen free)
exec 9>"$ITEM578_LEASE"
if ! flock -w "${ITEM578_LEASE_WAIT:-0}" 9; then say "LEASE-BUSY: the item lease is held by another job — one job at a time"; echo "LEASE-BUSY" > "$TAG/REFUSED"; exit 75; fi
A=$(avail); D=$(df -Pm / | awk 'NR==2 {print $4}')
# admission: the 35B load's measured peak RSS is 23.95 GiB (item 298) and 23.9 GiB on this bench's
# first load, so MemAvailable must be 30,000 MiB before the load (the floor to spare), whatever
# else is resident; root at the lease's 6,200 MiB
# the admission follows the floor the bench will apply: the 35B load's measured peak (24,500 MiB)
# plus the floor — 30,000 at the default floor (the CPU lane's figure), less under ITEM578_FLOOR_MIB
FLOOR_MIB=${ITEM578_FLOOR_MIB:-8000}
[ "$FLOOR_MIB" -ge 4000 ] 2>/dev/null || FLOOR_MIB=8000
# the DEVICE chain's load is larger than the CPU chain's (the device faces are staged in host
# memory at load: 28.0 GiB RSS, HWM 28.4, measured on the 35B) — its admission says so
LOAD_PEAK_MIB=24500
[ "${ITEM578_CHAIN:-cpu}" = device ] && LOAD_PEAK_MIB=28500
# ... plus the co-tenants' growth over the 160 s load (measured: 1.5 GB), so a load that would end
# under the floor never starts (each one is 160 s of the card under the lease)
ADM=$((LOAD_PEAK_MIB + FLOOR_MIB + 1500))
export ITEM578_FLOOR_MIB="$FLOOR_MIB"
say "floor ${FLOOR_MIB} MiB (admission ${ADM} MiB before the load)"
if [ "$A" -lt "$ADM" ] || [ "$D" -lt 6200 ]; then say "ADMISSION-REFUSED: MemAvailable $A MiB (need $ADM), root $D MiB (need 6200)"; echo "ADMISSION-REFUSED mem=$A root=$D" > "$TAG/REFUSED"; exit 73; fi
CHAIN=${ITEM578_CHAIN:-cpu}
BENCH_ARGS=()
if [ "$CHAIN" = device ]; then
  VF=$(vfree)
  if [ "${VF:-0}" -lt 4000 ]; then say "ADMISSION-REFUSED: vram free $VF MiB (the device chain needs 4000)"; echo "ADMISSION-REFUSED vram=$VF" > "$TAG/REFUSED"; exit 73; fi
  BENCH_ARGS+=(--device)
fi
SRVPIDS=()
say "chain=$CHAIN (placement per row comes from the bench's [chunk] lines)"
say "lease taken: mem $A MiB, root $D MiB, vram free $(vfree) MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
# ── the samplers: memory and disk every 2 s, the card every 1 s ──────────────────────────────
( while true; do echo "$(at) mem_mib=$(avail) root_mib=$(df -Pm / | awk 'NR==2 {print $4}') shm_mib=$(df -Pm /dev/shm | awk 'NR==2 {print $4}') load=$(cut -d' ' -f1-3 /proc/loadavg)"; sleep 2; done ) > "$TAG/mem.log" 9>&- & SP2=$!
( while true; do echo "$(at) $(nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu,power.draw --format=csv,noheader 2>/dev/null)"; sleep 1; done ) > "$TAG/vram.log" 9>&- & SP1=$!
( while true; do echo "$(at) $(others)"; sleep 15; done ) > "$TAG/others.log" 9>&- & SP4=$!
# the memory guard: THIS job's bench is stopped alone under 4,000 MiB of MemAvailable (the box
# would swap; the kernel's victim would be the largest resident set, this bench) — never another
# lane's process, by name or otherwise
( BENCH_PID=""; while true; do
    m=$(avail)
    if [ "$m" -lt 4000 ]; then
      BENCH_PID=$(pgrep -f "$ITEM578_BIN" | head -1)
      echo "$(at) FLOOR-GUARD: MemAvailable $m MiB under 4,000 — SIGTERM to the bench ${BENCH_PID:-none}"
      [ -n "$BENCH_PID" ] && kill -TERM "$BENCH_PID"
      echo "FLOOR-GUARD mem=$m" > "$TAG/FLOOR-GUARD"
      break
    fi
    sleep 5
  done ) >> "$LOG" 2>&1 9>&- & SP5=$!
cleanup() {
  kill $SP1 $SP2 $SP4 $SP5 2>/dev/null; wait $SP1 $SP2 $SP4 $SP5 2>/dev/null
  # EVERY llama-server this pass started is trapped (the PR 92 review's finding: the third profile
  # could outlive a pass that died between servers)
  for p in "${SRVPIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null && wait "$p" 2>/dev/null; done
  flock -u 9 2>/dev/null
  say "##### pass end: mem $(avail) MiB, root $(df -Pm / | awk 'NR==2 {print $4}') MiB, vram used peak $(awk -F', ' '{gsub(/ MiB/,"",$1); if ($1+0 > m) m=$1+0} END {print m}' "$TAG/vram.log") MiB"
}
trap cleanup EXIT
# ── ours: every arm from ONE load ───────────────────────────────────────────────────────────
say "== peregrine: arms $ARMS, prompts $PROMPTS, np $NP, n_gen $NG, ctx $CTX, repeat $REPEAT"
unset SERVEFOLD_CHUNKED_PREFILL SERVEFOLD_PREFILL_ROWS SERVEFOLD_GPU_PREFILL SERVEFOLD_VRAM_POOL SERVEFOLD_MOE_TIERS
unset SERVEFOLD_VRAM_POOL_BYTES SERVEFOLD_VRAM_POOL_UPLOAD_SHARE SERVEFOLD_VRAM_POOL_PROFILE SERVEFOLD_VRAM_POOL_REPORT SERVEFOLD_ROUTE_TALLY_FILE
# THE TIERED CONFIGURATION (Orca item 578, step 1c): ITEM578_POOL=1 arms the VRAM hot-expert pool
# beside the dense face with the dials the row names — ITEM578_POOL_BYTES (the byte budget; the
# default is the policy's 8 GB, too much for this card beside the face), ITEM578_POOL_SHARE (the
# upload share of misses, default the policy's 1 %), ITEM578_POOL_PROFILE (a route-tally file:
# the profiled static placement), ITEM578_POOL_REPORT (the report cadence in layer-calls,
# default 8192), ITEM578_TALLY_FILE (writes the route tally of the run there)
if [ "${ITEM578_POOL:-0}" = 1 ]; then
  export SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_REPORT="${ITEM578_POOL_REPORT:-8192}"
  [ -n "${ITEM578_POOL_BYTES:-}" ] && export SERVEFOLD_VRAM_POOL_BYTES="$ITEM578_POOL_BYTES"
  [ -n "${ITEM578_POOL_SHARE:-}" ] && export SERVEFOLD_VRAM_POOL_UPLOAD_SHARE="$ITEM578_POOL_SHARE"
  [ -n "${ITEM578_POOL_PROFILE:-}" ] && export SERVEFOLD_VRAM_POOL_PROFILE="$ITEM578_POOL_PROFILE"
  say "pool: bytes=${ITEM578_POOL_BYTES:-default} share=${ITEM578_POOL_SHARE:-default} profile=${ITEM578_POOL_PROFILE:-none}"
fi
# the route tally of the run (any configuration), written where ITEM578_TALLY_FILE names
[ -n "${ITEM578_TALLY_FILE:-}" ] && export SERVEFOLD_ROUTE_TALLY_FILE="$ITEM578_TALLY_FILE" && say "route tally -> $ITEM578_TALLY_FILE"
# the device chain: SERVEFOLD_GPU selects it (fresh_decode_state); the bench sets the dial per arm
if [ "$CHAIN" = device ]; then export SERVEFOLD_GPU=1; else unset SERVEFOLD_GPU; fi
# one peregrine bench process (ONE load): the samplers beside it, the rc and the row count logged
run_peregrine() {
  local OUT=$1; shift
  ( while true; do echo "$(at) load=$(cut -d' ' -f1-3 /proc/loadavg) mem_mib=$(avail)"; sleep 5; done ) > "$OUT.load" 9>&- & SP3=$!
  nice -n 5 "$ITEM578_BIN" "$ITEM578_GGUF" "$NP" "$NG" "$CTX" --arms "$ARMS" --repeat "$REPEAT" --prompts "$PROMPTS" --pin "$OUT.prompts.json" "${BENCH_ARGS[@]}" "$@" > "$OUT.rows.jsonl" 2> "$OUT.stderr" 9>&-
  PRC=$?; kill $SP3 2>/dev/null; wait $SP3 2>/dev/null
  say "peregrine $(basename "$OUT") rc=$PRC rows=$(grep -c '"kind":"row"' "$OUT.rows.jsonl") refused=$(grep -c '"kind":"refused"' "$OUT.rows.jsonl") pins ok $(grep -o '"pins_ok":[0-9]*' "$OUT.rows.jsonl" | tail -1) of $(grep -o '"pins_all":[0-9]*' "$OUT.rows.jsonl" | tail -1)"
  grep '"kind":"load"' "$OUT.rows.jsonl" | cut -c1-700
  [ "$PRC" -eq 0 ] || say "peregrine bench did not finish (rc $PRC) — the rows it wrote are kept"
}
if [ -n "$KV_ARMS" ]; then
  # ── THE KV SWEEP (Orca item 579): one load per arm; every load gated, refused never waited on ──
  say "== peregrine KV sweep: arms $KV_ARMS, prefill dial $KV_PREFILL, prompts $PROMPTS, np $NP, n_gen $NG, ctx $CTX, repeat $REPEAT; gate $LOAD_GATE_MIB MiB before every load"
  ARMS=$KV_PREFILL
  # the full arm's rows to pin against: this pass's own, or ITEM579_KV_REF (a previous pass's)
  FULLROWS=${ITEM579_KV_REF:-}
  for kvarm in ${KV_ARMS//,/ }; do
    A=$(avail); D=$(df -Pm / | awk 'NR==2 {print $4}')
    say "gate before the $kvarm load: MemAvailable $A MiB (gate $LOAD_GATE_MIB), root $D MiB (floor 8000), vram free $(vfree) MiB, load $(cut -d' ' -f1-3 /proc/loadavg), beside: $(others)"
    if [ "$A" -lt "$LOAD_GATE_MIB" ] || [ "$D" -lt 8000 ]; then
      say "LOAD-REFUSED: MemAvailable $A MiB (gate $LOAD_GATE_MIB), root $D MiB (floor 8000) — the $kvarm load does not start; nothing is waited on, nothing is killed"
      echo "LOAD-REFUSED arm=$kvarm mem=$A root=$D" > "$TAG/REFUSED-$kvarm"
      break
    fi
    EXTRA=(--kv "$kvarm")
    [ "$kvarm" = full ] && EXTRA+=(--two-backends "$KV_TWO")
    [ "$kvarm" != full ] && [ -n "$FULLROWS" ] && EXTRA+=(--kv-ref "$FULLROWS")
    say "== peregrine arm $kvarm: ${EXTRA[*]}"
    run_peregrine "$TAG/peregrine-$kvarm" "${EXTRA[@]}"
    [ "$kvarm" = full ] && FULLROWS="$TAG/peregrine-full.rows.jsonl" && cp -f "$TAG/peregrine-full.prompts.json" "$TAG/prompts.json"
    say "after the $kvarm load: mem $(avail) MiB, root $(df -Pm / | awk 'NR==2 {print $4}') MiB, vram free $(vfree) MiB"
  done
else
  say "== peregrine: arms $ARMS, prompts $PROMPTS, np $NP, n_gen $NG, ctx $CTX, repeat $REPEAT"
  run_peregrine "$TAG/peregrine"
fi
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
  # exec, so $! is the SERVER's pid (a bare subshell would leave an orphan when killed), and the
  # lease's fd closed for it: a child that inherits the lock fd keeps the lease alive after this
  # runner exits (the 77-minute self-inflicted hold of the first smoke, 05:55-07:29Z, was that)
  ( cd "$TAG" && exec "$SRV" -m "$ITEM578_GGUF" -c "$CTX" -np 1 --host 127.0.0.1 --port "$PORT" "${ARGS[@]}" > "$TAG/llama-$arm.server.log" 2>&1 ) 9>&- &
  SRVPID=$!
  SRVPIDS+=("$SRVPID")
  up=0
  # /health answers 503 with a JSON body while the model loads, so the gate is HTTP 200, not a reply
  for _ in $(seq 1 900); do
    code=$(curl -s --max-time 5 -o "$TAG/llama-$arm.health.json" -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null 9>&-)
    if [ "$code" = "200" ]; then up=1; break; fi
    kill -0 "$SRVPID" 2>/dev/null || break
    sleep 2
  done
  if [ "$up" != 1 ]; then
    say "llama.cpp $arm: server did not come up — kept the log"; tail -5 "$TAG/llama-$arm.server.log" | cut -c1-200
  else
    say "llama.cpp $arm: up (health $(cat "$TAG/llama-$arm.health.json" 2>/dev/null | cut -c1-80)), vram $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB used"
    curl -s --max-time 20 "http://127.0.0.1:$PORT/props" > "$TAG/llama-$arm.props.json" 2>/dev/null 9>&-
    # the lease's fd is CLOSED for every child: a child that inherits it keeps the lease alive
    # after this runner exits (the PR 92 review's finding)
    python3 "$HERE/item578-llamacpp-client.py" --port "$PORT" --prompts "$TAG/prompts.json" --repeat "$REPEAT" --n "$NG" --label "$arm" --out "$TAG/llama-$arm.rows.jsonl" 9>&-
    say "llama.cpp $arm: rows $(grep -c '"kind":"row"' "$TAG/llama-$arm.rows.jsonl") errors $(grep -c '"error"' "$TAG/llama-$arm.rows.jsonl")"
    grep '"kind":"row"' "$TAG/llama-$arm.rows.jsonl" | python3 -c '
import sys, json
for l in sys.stdin:
    r = json.loads(l)
    if "error" in r: print("   ", r["name"], "rep", r["repeat"], "ERROR", r["error"][:100]); continue
    print("   ", r["name"], "rep", r["repeat"], "prompt_n", r["prompt_tokens_server"], "ttft_ms", r["ttft_ms"], "prefill tok/s", r["prefill_tok_s"], "server pp", r["prompt_per_second_server"], "tg", r["predicted_per_second_server"], "out", r["out_tokens"], "stop", r["stop_type"], "load", r["load1_before"])
' 9>&-
  fi
  kill "$SRVPID" 2>/dev/null; wait "$SRVPID" 2>/dev/null; SRVPID=
  say "llama.cpp $arm: server stopped rc=$?; vram free $(vfree) MiB"
done
say "== table"
if [ -n "$KV_ARMS" ]; then
  python3 "$HERE/item579-kv-table.py" --run "$TAG" --arms "$KV_ARMS" --llama "$LLAMA" > "$TAG/TABLE.md" 2> "$TAG/table.err" 9>&- || { say "table rc=$? — see table.err"; tail -5 "$TAG/table.err"; }
else
  python3 "$HERE/item578-e3a-table.py" --run "$TAG" > "$TAG/TABLE.md" 2> "$TAG/table.err" 9>&- || { say "table rc=$? — see table.err"; tail -5 "$TAG/table.err"; }
fi
cat "$TAG/TABLE.md" 2>/dev/null | head -80
echo "$TAG" > "$ITEM578_WORK/run/LAST"
