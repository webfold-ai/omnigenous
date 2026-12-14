#!/bin/bash
# item523-zaya-chain.sh — the slice's leased jobs in order, stopping at the first failure.
# Each job takes the one hard shared lease by itself (scripts/item523-lease.sh), so the chain is
# still strictly one job at a time.   item523-zaya-chain.sh build convert-shard [selftest-gpu ...]
# Operately benchmark-qwen4-gsq-rco-2-GHqEBlVnjBQifCMXRHEP5Y (Orca item 523).
set -u
umask 077
S=${ITEM523_SCRIPTS:-$HOME/factory/item523-zaya/serving/peregrine/scripts}
RUN=$HOME/factory/item523-zaya-run
cd "$RUN" || exit 1
export ITEM523_SHA=${ITEM523_SHA:-unknown}
for spec in "$@"; do
  id=${spec%%:*}
  cmd=${spec#*:}
  echo "chain: start $id $(date -u +%FT%TZ) :: $cmd"
  "$S/item523-lease.sh" "$id" -- "$cmd"
  rc=$?
  echo "chain: $id rc=$rc $(date -u +%FT%TZ)"
  [ "$rc" -eq 0 ] || exit "$rc"
done
echo "chain: all done $(date -u +%FT%TZ)"
