#!/bin/sh
# Owned, scoped serial gate for item-120; invoke only through the installed box-run.
# Task: item-120-native-trainable-Bck9r0ZRBgDbya7THpCoKg
set -eu
: "${BOXRUN_WORK:?box-run is required}"
: "${CARGO_TARGET_DIR:?owned target is required}"
ROOT=/home/ctown-admin/factory
case "$PWD" in "$ROOT/apeiron-item120-b9795bc1"|"$ROOT/webtrainer-item120-b9795bc1") ;; *) echo 'wrong mirror' >&2; exit 70;; esac
case "$CARGO_TARGET_DIR" in "$ROOT/.target/apeiron-item120-b9795bc1"|"$ROOT/.target/webtrainer-item120-b9795bc1") ;; *) exit 70;; esac
CPU=${ITEM120_CPU:-0}
SECONDS_LIMIT=${ITEM120_SECONDS:-600}
RAM_KIB=${ITEM120_RAM_KIB:-3145728}
DISK_MIB=${ITEM120_DISK_MIB:-1536}
export CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 RUST_TEST_THREADS=1
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0
# No shared writable cargo cache. Apeiron's gate has zero external dependencies.
export CARGO_HOME="$BOXRUN_WORK/cargo-home"
mkdir -p "$CARGO_HOME"
exec 9>"$ROOT/.cargo-heavy.lock"
flock -n 9 || { echo 'BUSY cargo lock: yielded'; exit 75; }
exec 8>"$ROOT/.web-heavy.lock"
flock -n 8 || { echo 'BUSY web lock: yielded'; exit 75; }
free=$(df -Pm "$PWD" | awk 'NR==2 {print $4}')
mem=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
# Reserve the whole permitted increment above the unchanged 6000 MiB free floor.
[ "$free" -ge "$((6000+DISK_MIB))" ] && [ "$mem" -ge "$((RAM_KIB+1048576))" ] || { echo "CAPACITY refused free=$free mem=$mem"; exit 76; }
base=$(du -sm "$PWD" "$CARGO_TARGET_DIR" | awk '{s+=$1} END{print s}')
printf 'item120 gate cpu=%s ram_kib=%s disk_increment_mib=%s seconds=%s free_mib=%s mem_kib=%s baseline_mib=%s\n' "$CPU" "$RAM_KIB" "$DISK_MIB" "$SECONDS_LIMIT" "$free" "$mem" "$base"
printf 'command:'; printf ' %s' "$@"; printf '\n'
# Close inherited locks in the child; the supervising shell retains them through exit.
setsid timeout --signal=TERM --kill-after=5 "$SECONDS_LIMIT" taskset -c "$CPU" /usr/bin/time -v "$@" 9>&- 8>&- &
child=$!
(
    while kill -0 "$child" 2>/dev/null; do
        rss=$(ps -eo pgid=,rss= | awk -v g="$child" '$1==g {s+=$2} END {print s+0}')
        used=$(du -sm "$PWD" "$CARGO_TARGET_DIR" | awk '{s+=$1} END{print s}')
        disk=$(df -Pm "$PWD" | awk 'NR==2 {print $4}')
        if [ "$rss" -gt "$RAM_KIB" ] || [ "$((used-base))" -gt "$DISK_MIB" ] || [ "$disk" -lt 6000 ]; then
            echo "ITEM120 job cap: rss=$rss increment=$((used-base)) free=$disk" >&2
            ps -eo pid=,pgid=,rss=,comm= | awk -v g="$child" '$2==g' >&2
            for p in $(ps -eo pid=,pgid= | awk -v g="$child" '$2==g {print $1}'); do
                printf 'pid=%s ' "$p" >&2
                awk '/^(Rss|Pss):/ {printf "%s=%sKiB ", $1,$2} END {print ""}' "/proc/$p/smaps_rollup" >&2 2>/dev/null || true
            done
            /bin/kill -TERM -- "-$child" 2>/dev/null || true
            sleep 3
            /bin/kill -KILL -- "-$child" 2>/dev/null || true
            exit 0
        fi
        sleep 1
    done
) 9>&- 8>&- &
watchdog=$!
set +e
wait "$child"
rc=$?
kill "$watchdog" 2>/dev/null
wait "$watchdog" 2>/dev/null
set -e
printf 'item120 child_exit=%s\n' "$rc"
du -sm "$PWD" "$CARGO_TARGET_DIR"
exit "$rc"
