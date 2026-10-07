#!/bin/bash

set -o errexit
set -euo pipefail

# Sanity checks
if [[ "${WEBTRAIN_MAIN_HOST:-}" == "" ]]; then
    echo -e "\n[!] The WEBTRAIN_MAIN_HOST env variable was not set."
    exit 1
fi

if [[ "${WEBTRAIN_WORLD_SIZE:-}" == "" ]]; then
    echo -e "\n[!] The WEBTRAIN_WORLD_SIZE env variable was not set."
    exit 1
fi

if [[ "${WEBTRAIN_START_RANK:-}" == "" ]]; then
    echo -e "\n[!] The WEBTRAIN_START_RANK env variable was not set."
    exit 1
fi

if [[ "${WEBTRAIN_START_DEVICE:-}" == "" ]]; then
    echo -e "\n[!] The WEBTRAIN_START_DEVICE env variable was not set, defaulting to device 0"
    WEBTRAIN_START_DEVICE=0
fi

if [[ "${HF_MODEL_REPO:-}" == "" ]]; then
    echo -e "\n[!] The HF_MODEL_REPO env variable was not set."
    exit 1
fi

IMPL=${WEBTRAIN_IMPL:-python}

echo "
Multi-Node Psyche Sidecar
=========================
Main Host:      $WEBTRAIN_MAIN_HOST
World Size:     $WEBTRAIN_WORLD_SIZE
Starting rank:  $WEBTRAIN_START_RANK
Implementation: $IMPL
"

PID=0

handle_signal() {
    echo "Received signal, stopping..."
    if [[ $PID -ne 0 ]]; then
        kill -TERM "$PID" 2>/dev/null || true
        wait "$PID"
    fi
    exit 0
}

# Trap SIGTERM and SIGINT
trap handle_signal TERM INT

# after this time period, reset the restart counter
RESET_TIME=60
MAX_RESTARTS=5
num_restarts=0

# Pre-download the model
echo "Pre-downloading model ${HF_MODEL_REPO}..."
hf download ${HF_MODEL_REPO}

while true; do
    echo -e "\n[+] Starting $IMPL sidecars..."

    start_time=$SECONDS

    /bin/psyche-sidecar $IMPL \
        --main-host ${WEBTRAIN_MAIN_HOST} \
        --world-size ${WEBTRAIN_WORLD_SIZE} \
        --start-device ${WEBTRAIN_START_DEVICE} \
        --start-rank ${WEBTRAIN_START_RANK} &

    PID=$!
    wait "$PID" || true

    duration=$((SECONDS - start_time))
    EXIT_STATUS=$?
    echo -e "\n[!] Sidecar exited with status '$EXIT_STATUS'."

    PID=0

    if [ $duration -ge $RESET_TIME ]; then
        num_restarts=0
        echo "Sidecar ran for >${RESET_TIME} seconds, resetting restart counter"
    else
        ((num_restarts += 1))
    fi

    if [[ $num_restarts -ge $MAX_RESTARTS ]]; then
        echo -e "[!] Maximum restarts ($num_restarts) reached. Exiting..."
        exit 1
    fi

    echo "Waiting 5 seconds before restart..."
    sleep 5
done
