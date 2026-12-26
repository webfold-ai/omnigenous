#!/bin/bash
# item 708: rebuild the bench at the head (after the running pass ends), then the two B2 holds.
set -u
W=<lane>
export ROOT_FLOOR=4000 GATE_MIB=30000
M=$(ls -d $W/logs/rows-* | tail -1)
export M BIN=$W/bin/qwen4_e3a_bench GGUF=<cache>/item578-e3a/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf ITEM578_SWAP_FLOOR_MIB=0
# wait for the running bench to end before the binary is replaced
while pgrep -x qwen4_e3a_bench > /dev/null; do sleep 30; done
bash "$W/07-build-bench.sh" 2>&1 | tail -4
bash "$W/lease708-retry.sh" "rowsB2a: B2 32/2K" -- bash "$W/09g-rows-b2.sh" 2>&1 | tee -a "$M/summary-b2a.log" | grep --line-buffered -E "^-- |rc=|lease|ADMISSION|NOT RUN|busy|refused|arithmetic"
bash "$W/lease708-retry.sh" "rowsB2b: B2 8K" -- bash "$W/09h-b2-8k.sh" 2>&1 | tee -a "$M/summary-b2b.log" | grep --line-buffered -E "^-- |rc=|lease|ADMISSION|NOT RUN|busy|refused|arithmetic"
