#!/bin/bash
# vrampool desktop BUILD — run ON twn-desktop-liam (box-run does the mirroring and the
# preflight; this script is what box-run executes as its one command).
# Rules honoured: one process, CARGO_BUILD_JOBS=4 (box-run's env), nice 10 (box-run's wrapper,
# kept here too so a hand run is also safe), MemAvailable >= 2 GiB before the build.
set -euo pipefail
cd "$(dirname "$0")"

avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
a=$(avail)
echo "[build] MemAvailable ${a} MiB, disk: $(df -h / | awk 'NR==2{print $4" free of "$2}')"
if [ "$a" -lt 2048 ]; then
  echo "[build] MemAvailable ${a} MiB is under the 2 GiB floor — refusing to start"
  exit 75
fi

echo "[build] GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
  echo "[build] WARNING: nvidia-smi unavailable — the gpu-feature tests will skip and the pool arm cannot run"
}

# The build itself: peregrine with the gpu feature, the binaries the measurement runs —
# generate (the arms) and route_oracle (the tally file's oracle coverage in the summary).
cargo build -p peregrine --release --features gpu --example generate --example qwen4_first_rank --example route_oracle

# Rule 9 discipline: never run a binary out of a (possibly shared) target dir — private copies.
BIN=$HOME/peewee/factory/qwen4-bin
mkdir -p "$BIN"
for b in generate qwen4_first_rank route_oracle; do
  cp target/release/examples/"$b" "$BIN/$b-vrampool"
done
ln -sf "$BIN/route_oracle-vrampool" "$BIN/route_oracle"

# Verify the binaries are OURS — each string exists only in its slice's tree. The 08 Dec
# grid lost hours to a STALE generate-vrampool (built before ae243a72: no tally hook, no
# fill rule, no clean shutdown) — the moe-tally check below is the guard against that.
for b in generate-vrampool; do
  # grep -c (not -q): -q exits on the first match and SIGPIPEs strings, which pipefail
  # turns into a false "not our build" (the 09:53 build burned one launch on exactly that)
  strings "$BIN/$b" | grep -c "vram-pool" > /dev/null || { echo "[build] $b: no vram-pool tag — NOT our build"; exit 65; }
  strings "$BIN/$b" | grep -c "SERVEFOLD_GEN_TOKENS" > /dev/null || { echo "[build] $b: no token dial — stale source"; exit 65; }
  strings "$BIN/$b" | grep -c "moe-tally" > /dev/null || { echo "[build] $b: no route-tally hook — STALE (pre-ae243a72) build; check the source pipe"; exit 65; }
done
echo "[build] binaries copied to $BIN and verified (vram-pool tag + token dial + tally hook present)"
