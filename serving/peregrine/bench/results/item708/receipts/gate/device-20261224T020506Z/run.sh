#!/bin/bash
set -u
cd "<lane>/omnigenous"
export PEREGRINE_GGUF_FIXTURES=<fixtures> SERVEFOLD_VRAM_POOL_REPORT=0
pass=0; fail=0
while [ $# -gt 0 ]; do
  spec=$1; shift
  name=${spec%%=*}; flag=${spec#*=}; [ "$flag" = "$spec" ] && flag=
  log="<lane>/logs/device-20261224T020506Z/$(echo "$name" | tr ':' '_').log"
  echo "-- $(date -u +%FT%TZ) $name $flag"
  timeout 600 <shm>/target/debug/deps/peregrine-5863b2ddbee40400 "$name" --exact $flag --test-threads=1 --nocapture > "$log" 2>&1; rc=$?
  echo "   rc=$rc $(grep -E '^test result' "$log" | head -1)"
  [ $rc = 0 ] && pass=$((pass+1)) || fail=$((fail+1))
done
echo "== device tests: $pass passed, $fail failed (process exit codes)"
exit 0
