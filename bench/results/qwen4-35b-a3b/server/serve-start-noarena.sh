#!/bin/bash
# First start (PeeWee's final config): 10G scope, swap off, pool OFF, one RAM tier of
# Detached (setsid nohup), logged, waits for the listener.
BIN=/home/liam/peewee/serve-target/release/examples/qwen4_serve
LOG=/home/liam/peewee/serve/server.log
a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
if [ "${a:-0}" -lt 2 ]; then
  echo "MemAvailable ${a} GiB < 2 GiB - refusing to start (standing rule 8)"; exit 1
fi
rm -f "$LOG"
setsid nohup systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=0 --unit=servefold-first -- \
  sudo -n env HOME=/home/liam \
  SERVEFOLD_MOE_TIERS=52428800 SERVEFOLD_MOE_TIER0_BYTES=0 SERVEFOLD_VRAM_POOL=0 \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  "$BIN" /srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf 0.0.0.0:8090 q4 \
  > "$LOG" 2>&1 < /dev/null &
echo "launched; waiting for the listener (up to 15 min)..."
for i in $(seq 1 900); do grep -q "servefold listening" "$LOG" 2>/dev/null && break; sleep 1; done
if ! grep -q "servefold listening" "$LOG"; then
  echo "SERVER NEVER LISTENED"; tail -8 "$LOG"; exit 1
fi
grep -E "^\[load\]|servefold listening" "$LOG"
spid=$(pgrep -f "qwen4_serve" | head -1)
grep -E "VmRSS|VmHWM|VmSwap" /proc/$spid/status
