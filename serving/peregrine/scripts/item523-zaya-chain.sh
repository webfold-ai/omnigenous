#!/bin/bash
# item523-zaya-chain.sh — the slice's leased jobs in order, stopping at the first failure.
# Each job takes the one hard shared lease by itself (item523-lease.sh), so the chain is still
# strictly one job at a time.   item523-zaya-chain.sh build convert-shard [selftest-gpu ...]
# A spec is <job-id> or <job-id>:<command>; a bare job-id runs this checkout's usual runner.
# Operately benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
# Environment: ITEM523_WORK (required), ITEM523_SOURCE (required), the rest as for the runners.
set -u
umask 077
: "${ITEM523_WORK:?ITEM523_WORK must name the private work directory}"
: "${ITEM523_SOURCE:?ITEM523_SOURCE must name the checkpoint directory}"
export ITEM523_WORK ITEM523_SOURCE
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=${ITEM523_RUN:-$ITEM523_WORK/run}
mkdir -p "$RUN"
cd "$RUN" || exit 1
export ITEM523_SHA=${ITEM523_SHA:-unknown}
for spec in "$@"; do
  case "$spec" in
    build) cmd="$HERE/item523-zaya-build.sh" ;;
    convert-shard) cmd="$HERE/item523-zaya-convert.sh" ;;
    bench-gpu) cmd="$HERE/item523-zaya-bench.sh gpu 3 256,2048 128" ;;
    bench-cpu) cmd="$HERE/item523-zaya-bench.sh cpu 3 256,2048 128" ;;
    *:*) cmd=${spec#*:} ;;
    *) echo "unknown job spec '$spec' (use <job-id> or <job-id>:<command>)" >&2; exit 64 ;;
  esac
  id=${spec%%:*}
  echo "chain: start $id $(date -u +%FT%TZ) :: $cmd"
  "$HERE/item523-lease.sh" "$id" -- "$cmd"
  rc=$?
  echo "chain: $id rc=$rc $(date -u +%FT%TZ)"
  [ "$rc" -eq 0 ] || exit "$rc"
done
echo "chain: all done $(date -u +%FT%TZ)"
