#!/bin/bash
# item578 — the E3a pass (Orca item 578): the peregrine bench (every arm from ONE load) and the
# llama.cpp reference arms beside it on the same GGUF files, under the item lease, with the memory,
# VRAM and load-average samplers beside every row. Operately
# e3a-auto-sized-prefill-on-FwXqs1bfcWKmtYR6ZoGYpJ (Orca item 578).
#
#   item578-e3a-bench.sh <n_prompt> <n_gen> <ctx> <repeat> [--arms seq,16,32,64,auto]
#                                      [--prompts all|arithmetic,format,coding] [--llama L1,L2,L3|none]
#   ITEM578_CHAIN=device runs the qwen4exp DEVICE chain (Orca item 578: SERVEFOLD_GPU=1, the bench's
#   --device; the card must have 4,000 MiB free at admission); unset = the CPU control chain.
#
# THE KV SWEEP (Orca item 579, E3b; Operately e3b-int8-kv-resident-on-Hbjk37Q3qq7POwEvM0AV8u):
#   ITEM578_CHAIN=device ITEM578_KV_ARMS=full,half,quarter,floor runs the peregrine bench ONCE PER
#   KV ARM (the tier changes the context's recorded segments, so one load serves one arm; every
#   load gated at ITEM579_LOAD_GATE_MIB, default 42,000 MiB of MemAvailable — a 35B load takes
#   about 36 GB — refused, never waited on, never killed, the reading logged), rows in
#   peregrine-<arm>.rows.jsonl, every non-full arm pinned against the full arm's rows (--kv-ref),
#   the two-backends capture (--two-backends ITEM579_TWO_BACKENDS, default 3,39:2047) on the full
#   arm, the prefill dial ITEM579_PREFILL (default seq: main's served device default — the control
#   is the incumbent).
#
# THE LEASE PER PASS (item 579, STEP 2 — the 11:19Z stop: a runner that held the item lease across
# a whole 8K pass set starved the other lanes for six hours). In the sweep mode THIS process is a
# QUEUE and never holds the lease: every unit — one arm-repeat (ONE load and ONE repeat of every
# prompt: about 87 minutes at 8K) or one short arm (a llama.cpp profile) — is re-executed as a
# single-pass child (ITEM578_ONE_PASS=1) that takes the lease, runs the unit and releases it at
# exit. The wait on the lock is never longer than 900 s (ITEM578_LEASE_WAIT, capped); a hold that
# did not get the lease (rc 75) goes back into the queue after ITEM579_QUIET (default 60 s — the
# gap the other lanes' waiters take); a refused load (rc 73) is retried after ITEM579_REFUSE_PAUSE
# (default 600 s), at most ITEM579_MAX_REFUSALS (6) times; nothing is forced; every child of a
# hold runs with the lock fd closed (9>&-); no unit starts after ITEM579_DEADLINE (UTC). The
# 900-second hand-off rule, EVERY hold (the coordinator's ruling of 2026-12-18 19:0xZ, two
# reviewers queued behind 80-minute holds): after every hold that took the lease and released
# it the queue leaves the lease free for ITEM579_QUIET_AFTER_HOLD (default 900) s before the
# next unit and logs the gap — the queued waiters with their own ≤ 900 s waits get in; and once
# per launch (ITEM579_HANDOFF=1) the FIRST time a child SEES the lease free (a non-blocking
# probe) it leaves it free for 900 s and logs the wait (ITEM579_HANDOFF_MARKER, default
# run/HANDOFF-DONE). Every pass directory names the apeiron pin it ran at (APEIRON-PIN:
# ITEM579_APEIRON_PIN, else the `tag = "v…"` of the `apeiron = {…}` line of the peregrine
# manifest ITEM579_APEIRON_MANIFEST names); the table carries it per row. ITEM579_REPEAT_SETS (default <repeat>) is
# the number of repeat sets: set k of a tier arm pins against the full arm's rows of set k when
# they exist (ITEM579_KV_REF is the fallback); each pass directory carries its set in REPEAT-SET;
# ITEM579_FIRST_SET (default 1) continues a sweep from set k — the full arm lands first in every
# set, so a later launch's tier arms pin against that launch's own full rows.
# THE UNIT CAP (the coordinator's ruling of 2026-12-19 05:5xZ, after one 8K sequential hold ran
# 2 h 24 min under host load 60-80 and starved the lanes behind it): no hold exceeds its nominal
# duration × ITEM579_UNIT_FACTOR (default 1.5) — the nominal is the measured class of the unit (a
# peregrine arm-repeat: the 150 s load + three runs at the 8K full arm's 4.43 tok/s prefill and
# 5 tok/s decode; a llama.cpp profile: 15 min) — or ITEM579_UNIT_CAP seconds outright; a unit past
# the cap is stopped by its own runner (SIGTERM to this lane's bench or server only), its pass kept
# with the rows that completed (HOLD-KIND stopped-under-load), the stop recorded in run/refusals.log
# with elapsed, load and the rows done, owed a re-run (the queue re-queues it ITEM579_MAX_STOPS
# times, default 1, after the usual gap).
# The queue's record: run/queue-<ts>.log, run/passes-<ts> (the landed pass directories, one per
# line), run/refusals.log (every refused or stopped hold's record), run/sweep-<ts>-TABLE.md (the
# merged table over the landed passes).
#
# L1 = the runtime's own defaults (b 2048, ub 512, layers auto-fit); L2 = -b 512 -ub 512 (the
# pre-registration's "default"); L3 = -b 8192 -ub 8192. The llama.cpp arms are a label, never a
# row of ours: the client posts the SAME rendered prompts the peregrine bench wrote (--pin) as raw
# completions, greedy, no prompt reuse. One server at a time, loopback only, SIGTERM at the end.
# Runs beside the other lanes (owner ruling: the build box is a dedicated test machine): the other
# heavy jobs present are recorded per row and in the samplers, never waited on; a load that would
# not fit (MemAvailable under the gate before it) is refused, and the queue tries again later.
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
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
NP=${1:-2048}; NG=${2:-128}; CTX=${3:-12288}; REPEAT=${4:-3}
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
ONE_PASS=${ITEM578_ONE_PASS:-0}
LLAMA_ONLY=${ITEM578_LLAMA_ONLY:-}
# every helper closes the lock fd for its own children: while a hold's shell has fd 9 open, NO child
# it spawns — not even a `date` — inherits it (the rule: children with the lock fd closed)
at() { date -u +%FT%TZ 9>&-; }
avail() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo 9>&-; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 9>&- 2>/dev/null | head -1 9>&-; }
vused() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 9>&- 2>/dev/null | head -1 9>&-; }
rootfree() { df -Pm / 9>&- | awk 'NR==2 {print $4}' 9>&-; }
shmfree() { df -Pm /dev/shm 9>&- | awk 'NR==2 {print $4}' 9>&-; }
loadavg() { cut -d' ' -f1-3 /proc/loadavg 9>&-; }
# the single-pass child's pre-lease lines go to the queue's log (its stderr); the queue's own to
# its log; the child's post-lease lines to its pass.log (the redirect follows the pass directory)
say() { echo "$(at) $*"; }
TS=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$ITEM578_WORK/run"
past_deadline() { [ -n "${ITEM579_DEADLINE:-}" ] && [ "$(date -u +%s 9>&-)" -ge "$(date -u -d "$ITEM579_DEADLINE" +%s 9>&-)" ]; }
# the apeiron pin the bench's kernels come from: given, or the tag of the crate manifest's
# `apeiron = { git = …, tag = "v…" }` line (the lock carries many an apeiron), so every pass —
# the queue's children and a single-pass hold alike — names what it ran at
pin_of_manifest() { grep -E '^apeiron = ' "${ITEM579_APEIRON_MANIFEST:-/nonexistent}" 9>&- 2>/dev/null | grep -o 'tag = "v[0-9][0-9.]*"' 9>&- | grep -o 'v[0-9.]*' 9>&-; }
PIN=${ITEM579_APEIRON_PIN:-$(pin_of_manifest)}
[ -n "$PIN" ] || PIN=unlabelled
export ITEM579_APEIRON_PIN="$PIN"
# a pass directory that never reached a load: its log is appended to run/refusals.log, then the
# directory goes by the sanctioned form (never a recursive force-delete)
drop_stub() {
  [ -n "${TAG:-}" ] && [ -d "$TAG" ] || return 0
  { echo "== $(at) refused hold: np=$NP arm=${KV_ARMS:-none} llama=${LLAMA_ONLY:-$LLAMA} repeat-set ${ITEM579_REPEAT_SET:-1} tag=$TAG"; cat "$TAG/pass.log" 2>/dev/null 9>&-; } >> "$ITEM578_WORK/run/refusals.log"
  find "$TAG" -mindepth 1 -delete 9>&- && rmdir "$TAG" 9>&-
}

# ════════════════════════════════════════════════════════════════════════════════════════════
# THE QUEUE (the sweep mode without ITEM578_ONE_PASS): no lease here, ever — one child per hold
# ════════════════════════════════════════════════════════════════════════════════════════════
if [ -n "$KV_ARMS" ] && [ "$ONE_PASS" != 1 ]; then
  LOG=$ITEM578_WORK/run/queue-$TS.log
  exec >>"$LOG" 2>&1
  PASSES=$ITEM578_WORK/run/passes-$TS
  SETS=${ITEM579_REPEAT_SETS:-$REPEAT}
  FIRST=${ITEM579_FIRST_SET:-1}   # a later launch may continue from set k (ITEM579_FIRST_SET=k); the full arm lands first in every set
  QUIET=${ITEM579_QUIET:-60}; PAUSE=${ITEM579_REFUSE_PAUSE:-600}; MAXREF=${ITEM579_MAX_REFUSALS:-6}
  GAP=${ITEM579_QUIET_AFTER_HOLD:-900}   # the lease left free after EVERY hold: the hand-off, every hold
  MAXSTOPS=${ITEM579_MAX_STOPS:-1}        # a unit stopped under the unit cap is re-queued this many times
  WAIT=${ITEM579_LOCK_WAIT:-900}; [ "$WAIT" -gt 900 ] && WAIT=900   # never a wait longer than 900 s on the lock
  case "$NP" in *,*) say "the queue takes ONE length per invocation (got $NP)"; exit 64 ;; esac
  declare -A FULLTAG FULLPROMPTS
  units=()
  for rep in $(seq "$FIRST" "$SETS"); do
    for arm in ${KV_ARMS//,/ }; do units+=("$rep:$arm"); done
    # the llama.cpp rows ride on the FIRST set this launch runs
    if [ "$rep" -eq "$FIRST" ]; then for l in ${LLAMA//,/ }; do [ "$l" != none ] && units+=("$rep:llama-$l"); done; fi
  done
  say "##### KV sweep queue: np=$NP n_gen=$NG ctx=$CTX arms=$KV_ARMS prompts=$PROMPTS llama=$LLAMA sets=$SETS prefill=$KV_PREFILL gate=$LOAD_GATE_MIB MiB deadline=${ITEM579_DEADLINE:-none}"
  say "units: ${units[*]} — one hold each; the wait on the lock ≤ ${WAIT} s per attempt; rc 75 back after ${QUIET} s; a refused load back after ${PAUSE} s (≤ $MAXREF times); after EVERY hold the lease left free ${GAP} s; the first free sighting handed off once this launch (hand-off ${ITEM579_HANDOFF:-0}, marker ${ITEM579_HANDOFF_MARKER:-$ITEM578_WORK/run/HANDOFF-DONE}); apeiron pin $PIN"
  say "bin=$ITEM578_BIN gguf=$ITEM578_GGUF runtime=$ITEM578_RUNTIME lease=$ITEM578_LEASE"
  run_hold() { # one unit, re-executed as the single-pass child until it lands or gives up
    local rep=$1 arm=$2 kvarm= llama_arg=none tries=0 refusals=0 stops=0 rc ref=none
    local extra=()
    case "$arm" in
      llama-*) llama_arg=${arm#llama-}
               ref=${FULLPROMPTS[$rep]:-${ITEM578_PROMPTS:-}}
               [ -n "$ref" ] && [ -e "$ref" ] || { say "unit $rep:$arm: no rendered prompts of this length yet (ITEM578_PROMPTS unset, the full arm not landed) — skipped"; return 66; }
               extra+=(ITEM578_LLAMA_ONLY=$llama_arg ITEM578_PROMPTS=$ref) ;;
      full)   kvarm=full; ref=none ;;
      *)      kvarm=$arm
              ref=${FULLTAG[$rep]:+${FULLTAG[$rep]}/peregrine-full.rows.jsonl}; ref=${ref:-${ITEM579_KV_REF:-none}}
              [ -e "$ref" ] && extra+=(ITEM579_KV_REF=$ref) || ref=none ;;
    esac
    while :; do
      if past_deadline; then say "DEADLINE reached — not starting set $rep / $arm"; return 99; fi
      say "== unit set $rep / $arm: try $tries, refusals $refusals, pin ref=$ref"
      env ITEM578_ONE_PASS=1 ITEM579_REPEAT_SET=$rep ITEM579_TRY=$tries ITEM578_KV_ARMS=$kvarm ITEM578_LEASE_WAIT=$WAIT \
          ITEM579_REPEAT_SETS=$SETS "${extra[@]}" \
          bash "$SELF" "$NP" "$NG" "$CTX" 1 --arms "$ARMS" --prompts "$PROMPTS" --llama "$llama_arg" 9>&-
      rc=$?
      local tag; tag=$(cat "$ITEM578_WORK/run/LAST" 2>/dev/null 9>&-)
      if [ $rc -eq 0 ] && [ -n "$tag" ] && [ -d "$tag" ]; then
        echo "$tag" >> "$PASSES"
        say "unit set $rep / $arm LANDED: rc=$rc tag=$tag :: $(tail -1 "$tag/pass.log" 2>/dev/null 9>&- | cut -c1-200 9>&-)"
        case "$arm" in
          full)    FULLTAG[$rep]=$tag; FULLPROMPTS[$rep]=$tag/peregrine-full.prompts.json ;;
          llama-*) [ -z "${FULLPROMPTS[$rep]:-}" ] && FULLPROMPTS[$rep]=$tag/prompts.json ;;
        esac
        # THE HAND-OFF AFTER EVERY HOLD: the lease stays free for GAP seconds before the next
        # unit, so the lanes queued behind an 80-minute hold get in (logged; never skipped —
        # unless this was the last unit of the launch)
        if [ -n "${NEXT_UNIT:-}" ]; then
          say "HAND-OFF after the hold of set $rep / $arm: the lease left free for ${GAP} s before the next unit ($NEXT_UNIT) — every hold"
          sleep "$GAP"
          say "HAND-OFF after the hold: the ${GAP} s are over — the next unit queues"
        fi
        return 0
      fi
      if [ $rc -eq 75 ]; then say "unit set $rep / $arm: the lease was busy for the whole 900 s — back into the queue after ${QUIET} s (never forced)"; sleep "$QUIET"; tries=$((tries+1)); continue; fi
      if [ $rc -eq 74 ]; then
        # stopped under the unit cap (nominal × FACTOR): the rows that completed are kept (HOLD-KIND
        # stopped-under-load), the stop is in run/refusals.log; the unit is owed a re-run
        [ -n "$tag" ] && [ -d "$tag" ] && echo "$tag" >> "$PASSES"
        stops=$((stops+1))
        if [ "$stops" -le "$MAXSTOPS" ]; then
          say "unit set $rep / $arm: STOPPED under the unit cap (stop $stops) — the rows that completed are kept in $tag; owed a re-run: back after the ${GAP} s hand-off"
          say "HAND-OFF after the stopped hold: the lease left free for ${GAP} s (every hold)"; sleep "$GAP"
          tries=$((tries+1)); continue
        fi
        say "unit set $rep / $arm: stopped under the unit cap $stops times — given up for this launch; the rows that completed are kept in $tag"
        return 74
      fi
      if [ $rc -eq 73 ]; then refusals=$((refusals+1)); if [ "$refusals" -gt "$MAXREF" ]; then say "unit set $rep / $arm: $MAXREF refusals — given up"; return 73; fi; say "unit set $rep / $arm: admission/load refused (rc 73) — a ${PAUSE} s pause, then once more"; sleep "$PAUSE"; tries=$((tries+1)); continue; fi
      say "unit set $rep / $arm ended rc=$rc — the rows it wrote are kept; moving on"
      [ -n "$tag" ] && [ -d "$tag" ] && echo "$tag" >> "$PASSES"
      return $rc
    done
  }
  last=${#units[@]}
  for i in "${!units[@]}"; do
    u=${units[$i]}
    NEXT_UNIT=""; [ "$i" -lt $((last - 1)) ] && NEXT_UNIT=${units[$((i + 1))]}
    run_hold "${u%%:*}" "${u#*:}" || say "unit ${u}: ended rc $?"
  done
  NEXT_UNIT=; unset NEXT_UNIT
  say "== the merged table over the landed passes"
  if [ -s "$PASSES" ]; then
    python3 "$HERE/item579-kv-table.py" --run "$(paste -sd, "$PASSES")" --arms "$KV_ARMS" --llama "$LLAMA" > "$ITEM578_WORK/run/sweep-$TS-TABLE.md" 2> "$ITEM578_WORK/run/sweep-$TS-table.err"
    rc=$?; [ $rc -eq 0 ] || say "table rc=$rc — see sweep-$TS-table.err"; head -40 "$ITEM578_WORK/run/sweep-$TS-TABLE.md" 9>&-
  else
    say "no pass landed — no table"
  fi
  say "##### queue end: passes $(paste -sd, "$PASSES" 2>/dev/null)"
  echo "$TS" > "$ITEM578_WORK/run/QUEUE-LAST"
  exit 0
fi

# ════════════════════════════════════════════════════════════════════════════════════════════
# ONE PASS (the E3a mode's single invocation, or the sweep's single-pass child): the lease, the
# load(s), the rows, the table; the lease released at exit
# ════════════════════════════════════════════════════════════════════════════════════════════
# ── the 900-second hand-off rule (item 579): the FIRST time this lane SEES the lease free it
#    leaves it free for 900 s so another lane can take it, and logs the wait; then it queues.
#    ITEM579_HANDOFF_SECONDS (default 900 — the rule) exists for the dry run only ─────────────
LEASE_WAIT=${ITEM578_LEASE_WAIT:-0}
[ "$LEASE_WAIT" -gt 900 ] && LEASE_WAIT=900   # never a wait longer than 900 s on the lock
HANDOFF_S=${ITEM579_HANDOFF_SECONDS:-900}
if [ "${ITEM579_HANDOFF:-0}" = 1 ]; then
  MARKER=${ITEM579_HANDOFF_MARKER:-$ITEM578_WORK/run/HANDOFF-DONE}
  if [ -e "$MARKER" ]; then
    say "HAND-OFF: already honoured for this sweep ($(cat "$MARKER" 2>/dev/null 9>&-)) — the hold queues for the lease"
  else
    exec 9>"$ITEM578_LEASE"
    if flock -n 9; then
      flock -u 9
      say "HAND-OFF: the lease was FREE at $(at) — left free for ${HANDOFF_S} s per the hand-off rule (another lane may take it; this one queues after)"
      sleep "$HANDOFF_S" 9>&-
      say "HAND-OFF: the ${HANDOFF_S} s are over at $(at) — queueing for the lease now"
      date -u +%FT%TZ 9>&- > "$MARKER"
    else
      say "HAND-OFF: the lease was BUSY at $(at) — nothing to hand off; queueing (the rule applies to a lease seen free, and stays armed)"
    fi
  fi
fi
# the lease: at most ITEM578_LEASE_WAIT seconds (capped at 900); a busy lease is rc 75, never forced
if [ "$ONE_PASS" = 1 ]; then
  say "##### hold: np=$NP n_gen=$NG ctx=$CTX arms=$ARMS prompts=$PROMPTS kv=${KV_ARMS:-none} llama=${LLAMA_ONLY:-$LLAMA} repeat-set ${ITEM579_REPEAT_SET:-1} try ${ITEM579_TRY:-0} (wait ≤ ${LEASE_WAIT}s on the lock)"
else
  TAG=$ITEM578_WORK/run/e3a-$TS
  mkdir -p "$TAG"
  LOG=$TAG/pass.log
  exec >>"$LOG" 2>&1
  say "##### E3a pass: np=$NP n_gen=$NG ctx=$CTX repeat=$REPEAT arms=$ARMS prompts=$PROMPTS llama=$LLAMA"
fi
exec 9>"$ITEM578_LEASE"
if ! flock -w "$LEASE_WAIT" 9; then
  say "LEASE-BUSY: the item lease is held by another job after a ${LEASE_WAIT} s wait — back into the queue (one job at a time, never forced)"
  [ "$ONE_PASS" = 1 ] || { echo "LEASE-BUSY" > "$TAG/REFUSED"; exit 75; }
  exit 75
fi
if [ "$ONE_PASS" = 1 ]; then
  TAG=$ITEM578_WORK/run/e3a-$TS
  mkdir -p "$TAG"
  LOG=$TAG/pass.log
  exec >>"$LOG" 2>&1
  say "##### hold (lease taken $(at)): np=$NP n_gen=$NG ctx=$CTX arms=$ARMS prompts=$PROMPTS kv=${KV_ARMS:-none} llama=${LLAMA_ONLY:-$LLAMA} repeat-set ${ITEM579_REPEAT_SET:-1} try ${ITEM579_TRY:-0}"
  echo "${ITEM579_REPEAT_SET:-1}" > "$TAG/REPEAT-SET"
  echo "${ITEM579_APEIRON_PIN:-unlabelled}" > "$TAG/APEIRON-PIN"
fi
say "gguf=$ITEM578_GGUF bin=$ITEM578_BIN runtime=$ITEM578_RUNTIME tag=$TAG"
# ── beside the others (owner ruling: the build box is a dedicated test machine; lanes run beside
#    each other): the other heavy jobs are RECORDED, never waited on — per row by the bench, and
#    here every 15 s with the resident size, for the table's statement ──────────────────────
others() { ps -eo pid,rss,comm 9>&- | grep -E "aeneas|qsa_field|prompt_stage_peaks|llama-server|bonsai25_bench|zaya1|qwen4_serve|cargo|rustc" 9>&- | awk '{printf "%s:%s:%dMiB ", $3, $1, $2/1024}' 9>&-; }
OTHER=$(others)
if [ -n "$OTHER" ]; then say "beside: $OTHER"; echo "$OTHER" > "$TAG/BESIDE"; fi
[ -x "$ITEM578_BIN" ] || { say "no binary at $ITEM578_BIN"; exit 66; }
[ -e "$ITEM578_GGUF" ] || { say "no GGUF at $ITEM578_GGUF"; exit 66; }
SRV=$ITEM578_RUNTIME/llama-server
[ -x "$SRV" ] || { say "no llama-server in $ITEM578_RUNTIME"; exit 66; }
A=$(avail); D=$(rootfree)
# admission: the 35B load's measured peak RSS is 23.95 GiB (item 298) and 23.9 GiB on this bench's
# first load, so MemAvailable must cover it plus the floor, whatever else is resident; root at
# the lease's floor. The floor the bench will apply: ITEM578_FLOOR_MIB (default 8000).
FLOOR_MIB=${ITEM578_FLOOR_MIB:-8000}
[ "$FLOOR_MIB" -ge 4000 ] 2>/dev/null || FLOOR_MIB=8000
# the DEVICE chain's load is larger than the CPU chain's (the device faces are staged in host
# memory at load: 28.0 GiB RSS, HWM 28.4, measured on the 35B)
LOAD_PEAK_MIB=${ITEM578_LOAD_PEAK_MIB:-24500}
[ "${ITEM578_CHAIN:-cpu}" = device ] && LOAD_PEAK_MIB=${ITEM578_LOAD_PEAK_MIB:-28500}
# ... plus the co-tenants' growth over the 160 s load (measured: 1.5 GB), so a load that would end
# under the floor never starts (each one is 160 s of the card under the lease)
ADM=$((LOAD_PEAK_MIB + FLOOR_MIB + 1500))
export ITEM578_FLOOR_MIB="$FLOOR_MIB"
say "floor ${FLOOR_MIB} MiB (admission ${ADM} MiB before the load; the KV loads' gate $LOAD_GATE_MIB MiB)"
ROOT_FLOOR=${ITEM578_ROOT_FLOOR_MIB:-6200}
if [ "$A" -lt "$ADM" ] || [ "$D" -lt "$ROOT_FLOOR" ]; then
  say "ADMISSION-REFUSED: MemAvailable $A MiB (need $ADM), root $D MiB (need $ROOT_FLOOR)"
  echo "ADMISSION-REFUSED mem=$A root=$D" > "$TAG/REFUSED"
  [ "$ONE_PASS" = 1 ] && { drop_stub; exit 73; }
  exit 73
fi
CHAIN=${ITEM578_CHAIN:-cpu}
BENCH_ARGS=()
if [ "$CHAIN" = device ]; then
  VF=$(vfree)
  if [ "${VF:-0}" -lt 4000 ]; then
    say "ADMISSION-REFUSED: vram free $VF MiB (the device chain needs 4000)"
    echo "ADMISSION-REFUSED vram=$VF" > "$TAG/REFUSED"
    [ "$ONE_PASS" = 1 ] && { drop_stub; exit 73; }
    exit 73
  fi
  BENCH_ARGS+=(--device)
fi
SRVPIDS=()
say "chain=$CHAIN (placement per row comes from the bench's [chunk] lines)"
say "lease taken: mem $A MiB, root $D MiB, vram free $(vfree) MiB, load $(loadavg)"
# ── the samplers: memory and disk every 2 s, the card every 1 s ──────────────────────────────
( while true; do echo "$(at) mem_mib=$(avail) root_mib=$(rootfree) shm_mib=$(shmfree) load=$(loadavg)"; sleep 2; done ) > "$TAG/mem.log" 9>&- & SP2=$!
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
  trap - EXIT
  kill $SP1 $SP2 $SP4 $SP5 ${WD:-} 2>/dev/null; wait $SP1 $SP2 $SP4 $SP5 ${WD:-} 2>/dev/null
  # EVERY llama-server this pass started is trapped (the PR 92 review's finding: the third profile
  # could outlive a pass that died between servers)
  for p in "${SRVPIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null && wait "$p" 2>/dev/null; done
  # the lease is released HERE, before the pass's last line: the next lane's waiter takes it while
  # this process finishes its log
  flock -u 9 2>/dev/null; exec 9>&-
  say "##### pass end: mem $(avail) MiB, root $(rootfree) MiB, vram used peak $(awk -F', ' '{gsub(/ MiB/,"",$1); if ($1+0 > m) m=$1+0} END {print m}' "$TAG/vram.log") MiB — the lease released $(at)"
}
trap cleanup EXIT
# ── THE UNIT CAP: a watchdog of this hold's own, closed-fd, that stops THIS lane's bench or server
#    at nominal × FACTOR (ITEM579_UNIT_CAP seconds outright) and marks the pass stopped-under-load ──
UNIT_FACTOR=${ITEM579_UNIT_FACTOR:-1.5}
if [ -n "$LLAMA_ONLY" ]; then NOMINAL_S=900; else NOMINAL_S=$(awk -v np="$NP" -v ng="$NG" 'BEGIN { printf "%d", 150 + 3 * (np / 4.43 + ng / 5) }' 9>&-); fi
UNIT_CAP=${ITEM579_UNIT_CAP:-$(awk -v n="$NOMINAL_S" -v f="$UNIT_FACTOR" 'BEGIN { printf "%d", n * f }' 9>&-)}
HOLD_T0=$(date -u +%s 9>&-)
(
  sleep "$UNIT_CAP" 9>&-
  # only THIS hold's own children: a watchdog outliving its hold (an early exit) finds no parent
  # and kills nothing
  kill -0 "$PPID" 2>/dev/null || exit 0
  b=$(pgrep -P "$PPID" -f "$ITEM578_BIN" 9>&- | head -1 9>&-)
  srv=$(pgrep -P "$PPID" -f "llama-server" 9>&- | head -1 9>&-)
  echo "$(at) UNIT-CAP: ${UNIT_CAP} s reached (nominal ${NOMINAL_S} s × ${UNIT_FACTOR}) under load $(loadavg) — SIGTERM to this hold's bench ${b:-none} / server ${srv:-none}; the rows that completed are kept, the unit is owed a re-run"
  echo "stopped-under-load" > "$TAG/STOPPED"
  [ -n "$b" ] && kill -TERM "$b"
  [ -n "$srv" ] && kill -TERM "$srv"
) >> "$LOG" 2>&1 9>&- & WD=$!
# ── ours: every arm from ONE load ───────────────────────────────────────────────────────────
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
  ( while true; do echo "$(at) load=$(loadavg) mem_mib=$(avail)"; sleep 5; done ) > "$OUT.load" 9>&- & SP3=$!
  nice -n 5 "$ITEM578_BIN" "$ITEM578_GGUF" "$NP" "$NG" "$CTX" --arms "$ARMS" --repeat "$REPEAT" --prompts "$PROMPTS" --pin "$OUT.prompts.json" "${BENCH_ARGS[@]}" "$@" > "$OUT.rows.jsonl" 2> "$OUT.stderr" 9>&-
  PRC=$?; kill $SP3 $WD 2>/dev/null; wait $SP3 $WD 2>/dev/null
  say "peregrine $(basename "$OUT") rc=$PRC rows=$(grep -c '"kind":"row"' "$OUT.rows.jsonl" 9>&-) refused=$(grep -c '"kind":"refused"' "$OUT.rows.jsonl" 9>&-) pins ok $(grep -o '"pins_ok":[0-9]*' "$OUT.rows.jsonl" 9>&- | tail -1 9>&-) of $(grep -o '"pins_all":[0-9]*' "$OUT.rows.jsonl" 9>&- | tail -1 9>&-)"
  grep '"kind":"load"' "$OUT.rows.jsonl" 9>&- | cut -c1-700 9>&-
  [ "$PRC" -eq 0 ] || say "peregrine bench did not finish (rc $PRC) — the rows it wrote are kept"
}
REFUSED_LOAD=0
LREP=$REPEAT
if [ -n "$LLAMA_ONLY" ]; then
  # ── the short arm: one llama.cpp profile over the rendered prompts of this length, every repeat
  #    set in the one server session (ITEM579_REPEAT_SETS) ────────────────────────────────────
  LREP=${ITEM579_REPEAT_SETS:-$REPEAT}
  say "== llama-only hold: $LLAMA_ONLY over $ITEM578_PROMPTS (repeat $LREP)"
  cp -f "$ITEM578_PROMPTS" "$TAG/prompts.json"
  LLAMA=$LLAMA_ONLY
elif [ -n "$KV_ARMS" ]; then
  # ── THE KV SWEEP (Orca item 579): one load per arm; every load gated, refused never waited on ──
  say "== peregrine KV sweep: arms $KV_ARMS, prefill dial $KV_PREFILL, prompts $PROMPTS, np $NP, n_gen $NG, ctx $CTX, repeat $REPEAT; gate $LOAD_GATE_MIB MiB before every load"
  ARMS=$KV_PREFILL
  # the full arm's rows to pin against: ITEM579_KV_REF (the queue passes set k's full pass, or the fallback)
  FULLROWS=${ITEM579_KV_REF:-}
  for kvarm in ${KV_ARMS//,/ }; do
    A=$(avail); D=$(rootfree)
    say "gate before the $kvarm load: MemAvailable $A MiB (gate $LOAD_GATE_MIB), root $D MiB (floor $FLOOR_MIB), vram free $(vfree) MiB, load $(loadavg), beside: $(others)"
    if [ "$A" -lt "$LOAD_GATE_MIB" ] || [ "$D" -lt "$FLOOR_MIB" ]; then
      say "LOAD-REFUSED: MemAvailable $A MiB (gate $LOAD_GATE_MIB), root $D MiB (floor $FLOOR_MIB) — the $kvarm load does not start; nothing is waited on, nothing is killed"
      echo "LOAD-REFUSED arm=$kvarm mem=$A root=$D" > "$TAG/REFUSED-$kvarm"
      REFUSED_LOAD=1
      break
    fi
    EXTRA=(--kv "$kvarm")
    [ "$kvarm" = full ] && EXTRA+=(--two-backends "$KV_TWO")
    [ "$kvarm" != full ] && [ -n "$FULLROWS" ] && EXTRA+=(--kv-ref "$FULLROWS")
    say "== peregrine arm $kvarm: ${EXTRA[*]}"
    [ -n "$FULLROWS" ] && [ "$kvarm" != full ] && echo "$FULLROWS" > "$TAG/KV-REF"
    run_peregrine "$TAG/peregrine-$kvarm" "${EXTRA[@]}"
    [ "$kvarm" = full ] && FULLROWS="$TAG/peregrine-full.rows.jsonl" && cp -f "$TAG/peregrine-full.prompts.json" "$TAG/prompts.json"
    say "after the $kvarm load: mem $(avail) MiB, root $(rootfree) MiB, vram free $(vfree) MiB"
  done
else
  say "== peregrine: arms $ARMS, prompts $PROMPTS, np $NP, n_gen $NG, ctx $CTX, repeat $REPEAT"
  run_peregrine "$TAG/peregrine"
  [ -e "$TAG/peregrine.prompts.json" ] && cp -f "$TAG/peregrine.prompts.json" "$TAG/prompts.json"
fi
if [ "$REFUSED_LOAD" = 1 ]; then
  say "the hold's load was refused by the gate — rc 73 back to the queue (the reading is above and in run/refusals.log)"
  [ "$ONE_PASS" = 1 ] && { drop_stub; exit 73; }
  exit 73
fi
record_stop() { # the unit cap tripped: the pass is KEPT with the rows that completed; owed a re-run
  local el=$(( $(date -u +%s 9>&-) - HOLD_T0 ))
  echo "stopped-under-load" > "$TAG/HOLD-KIND"
  local nrows; nrows=$(ls "$TAG"/peregrine-*.rows.jsonl 9>&- | xargs cat 9>&- | grep -c '"kind":"row"' 9>&-)
  { echo "== $(at) STOPPED UNDER THE UNIT CAP: np=$NP arm=${KV_ARMS:-none} llama=${LLAMA_ONLY:-$LLAMA} repeat-set ${ITEM579_REPEAT_SET:-1} pass=$TAG — the cap ${UNIT_CAP} s (nominal ${NOMINAL_S} s × ${UNIT_FACTOR}) reached after ${el} s of the hold under load $(loadavg); rows completed and kept: $nrows (tokens done of the interrupted run: not reported by the bench mid-run); OWED A RE-RUN"; } >> "$ITEM578_WORK/run/refusals.log"
  echo "$TAG" > "$ITEM578_WORK/run/LAST"
  kill $WD 2>/dev/null; wait $WD 2>/dev/null
}
if [ -e "$TAG/STOPPED" ] && [ -z "$LLAMA_ONLY" ]; then
  record_stop
  say "the hold was stopped under the unit cap — rc 74 back to the queue (the rows that completed are kept; owed a re-run)"
  exit 74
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
  [ -e "$TAG/prompts.json" ] || { say "llama.cpp $arm: no rendered prompts in this pass — skipped"; continue; }
  A=$(avail)
  if [ "$A" -lt "$LOAD_GATE_MIB" ]; then
    say "LOAD-REFUSED: MemAvailable $A MiB (gate $LOAD_GATE_MIB) before the llama.cpp $arm server — it does not start; nothing is waited on, nothing is killed"
    echo "LOAD-REFUSED llama=$arm mem=$A" > "$TAG/REFUSED-llama-$arm"; REFUSED_LOAD=1; continue
  fi
  say "== llama.cpp $arm: ${ARGS[*]:-<defaults>} (ngl ${NGL:-auto}), port $PORT, gate MemAvailable $A MiB"
  # exec, so $! is the SERVER's pid (a bare subshell would leave an orphan when killed), and the
  # lease's fd closed for it: a child that inherits the lock fd keeps the lease alive after this
  # runner exits (the 77-minute self-inflicted hold of the first smoke, 05:55-07:29Z, was that)
  ( cd "$TAG" && exec "$SRV" -m "$ITEM578_GGUF" -c "$CTX" -np 1 --host 127.0.0.1 --port "$PORT" "${ARGS[@]}" > "$TAG/llama-$arm.server.log" 2>&1 ) 9>&- &
  SRVPID=$!
  SRVPIDS+=("$SRVPID")
  up=0
  # /health answers 503 with a JSON body while the model loads, so the gate is HTTP 200, not a reply
  for _ in $(seq 1 900 9>&-); do
    code=$(curl -s --max-time 5 -o "$TAG/llama-$arm.health.json" -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null 9>&-)
    if [ "$code" = "200" ]; then up=1; break; fi
    kill -0 "$SRVPID" 2>/dev/null || break
    sleep 2
  done
  if [ "$up" != 1 ]; then
    say "llama.cpp $arm: server did not come up — kept the log"; tail -5 "$TAG/llama-$arm.server.log" 9>&- | cut -c1-200 9>&-
  else
    say "llama.cpp $arm: up (health $(cat "$TAG/llama-$arm.health.json" 2>/dev/null 9>&- | cut -c1-80 9>&-)), vram $(vused) MiB used"
    curl -s --max-time 20 "http://127.0.0.1:$PORT/props" > "$TAG/llama-$arm.props.json" 2>/dev/null 9>&-
    # the lease's fd is CLOSED for every child: a child that inherits it keeps the lease alive
    # after this runner exits (the PR 92 review's finding)
    python3 "$HERE/item578-llamacpp-client.py" --port "$PORT" --prompts "$TAG/prompts.json" --repeat "$LREP" --n "$NG" --label "$arm" --out "$TAG/llama-$arm.rows.jsonl" 9>&-
    say "llama.cpp $arm: rows $(grep -c '"kind":"row"' "$TAG/llama-$arm.rows.jsonl" 9>&-) errors $(grep -c '"error"' "$TAG/llama-$arm.rows.jsonl" 9>&-)"
    grep '"kind":"row"' "$TAG/llama-$arm.rows.jsonl" 9>&- | python3 -c '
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
if [ -e "$TAG/STOPPED" ] && [ -n "$LLAMA_ONLY" ]; then
  record_stop
  say "the llama.cpp hold was stopped under the unit cap — rc 74 back to the queue (the rows that completed are kept; owed a re-run)"
  exit 74
fi
kill $WD 2>/dev/null; wait $WD 2>/dev/null
say "== table"
if [ -n "$KV_ARMS" ] || [ -n "$LLAMA_ONLY" ]; then
  python3 "$HERE/item579-kv-table.py" --run "$TAG" --arms "${KV_ARMS:-full,half,quarter,floor}" --llama "$LLAMA" > "$TAG/TABLE.md" 2> "$TAG/table.err" 9>&- || { say "table rc=$? — see table.err"; tail -5 "$TAG/table.err" 9>&-; }
else
  python3 "$HERE/item578-e3a-table.py" --run "$TAG" > "$TAG/TABLE.md" 2> "$TAG/table.err" 9>&- || { say "table rc=$? — see table.err"; tail -5 "$TAG/table.err" 9>&-; }
fi
cat "$TAG/TABLE.md" 2>/dev/null 9>&- | head -80 9>&-
if [ "$REFUSED_LOAD" = 1 ]; then
  if [ -n "$LLAMA_ONLY" ]; then
    # a llama-only hold whose server was refused carries nothing: rc 73 back to the queue
    say "the llama.cpp load was refused by the gate — rc 73 back to the queue (the reading is above and in run/refusals.log)"
    drop_stub; exit 73
  fi
  # a pass whose peregrine rows landed keeps them and its refused llama arm is marked: the E3a
  # mode's master sees rc 0 (the pass stands; the marker names the refused load)
  say "a llama.cpp load of this hold was refused by the gate — the pass is kept (REFUSED-llama-* in it)"
  echo "$TAG" > "$ITEM578_WORK/run/LAST"
  exit 0
fi
echo "$TAG" > "$ITEM578_WORK/run/LAST"
exit 0
