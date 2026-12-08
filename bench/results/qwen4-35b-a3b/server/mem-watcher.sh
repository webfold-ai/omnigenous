#!/bin/bash
# The 2-GiB watcher (PeeWee's bound): stop the serving scope the moment MemAvailable
# drops under 2 GiB. Logs to watch.log and exits after the kill.
UNIT=servefold-first.scope
LOG=/home/liam/peewee/serve/watch.log
while true; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "${a:-99}" -lt 2 ]; then
    echo "$(date -u +%H:%M:%S) MemAvailable ${a} GiB < 2 GiB - stopping $UNIT" >> "$LOG"
    systemctl --user stop "$UNIT" 2>>"$LOG"
    sleep 2
    pgrep -f qwen4_serve >/dev/null && pkill -f "qwen4_serve /srv/models" >>"$LOG" 2>&1
    echo "$(date -u +%H:%M:%S) killed; MemAvailable now $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) GiB" >> "$LOG"
    exit 0
  fi
  sleep 2
done
