#!/bin/bash
cd ~/peewee/serve
source ~/.cargo/env
: > build-mem.log
( while true; do awk "/MemAvailable/{print systime(), int($2/1024)}" /proc/meminfo >> build-mem.log; sleep 10; done ) &
MEMMON=
CARGO_BUILD_JOBS=4 nice -n 10 env RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=/home/liam/peewee/serve-target   ~/.cargo/bin/cargo build --release -p peregrine --features gpu --example qwen4_serve > build.log 2>&1 &
BUILD=
while kill -0 $BUILD 2>/dev/null; do
  a=$(awk "/MemAvailable/{print int($2/1024)}" /proc/meminfo)
  if [ "$a" -lt 2 ]; then
    echo "MEM LOW ($a GiB) - killing build $BUILD" >> build.log
    kill $BUILD 2>/dev/null
  fi
  sleep 15
done
kill $MEMMON 2>/dev/null
wait $BUILD; rc=$?
echo "BUILD-EXIT rc=$rc" >> build.log
exit $rc
