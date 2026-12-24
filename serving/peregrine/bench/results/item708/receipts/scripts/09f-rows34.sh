#!/bin/bash
# item 708: passes 3 and 4 standalone (the driver was terminated by this lane's own cleanup at the
# pass-3 wait): B's 8K row, then llama.cpp b13171 on the same prompts. Serialized with pass 1 by
# the lease. Env as the driver set it.
set -u
W=<lane>
export ROOT_FLOOR=4000 GATE_MIB=30000
M=$(ls -d $W/logs/rows-* | tail -1)
export M BIN=$W/bin/qwen4_e3a_bench GGUF=<cache>/item578-e3a/gguf/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf ITEM578_SWAP_FLOOR_MIB=0
unset SERVEFOLD_CHUNKED_PREFILL SERVEFOLD_GPU_PREFILL SERVEFOLD_MOE_TIERS PREFILL_MATCH_DECODE SERVEFOLD_VRAM_POOL SERVEFOLD_VRAM_POOL_BYTES SERVEFOLD_VRAM_POOL_REPORT SERVEFOLD_EXPERT_BATCH
export SERVEFOLD_GPU=1
bash "$W/lease708-retry.sh" "rows3: B 8K" -- bash "$W/09c-rows3.sh" 2>&1 | tee -a "$M/summary-pass3.log" | grep --line-buffered -E "^-- |rc=|lease|ADMISSION|NOT RUN|busy|refused|arithmetic"
bash "$W/lease708-retry.sh" "rows4: llama.cpp 2K + 8K" -- bash "$W/09d-llama.sh" 2>&1 | tee -a "$M/summary-pass4.log" | grep --line-buffered -E "^-- |rc=|lease|ADMISSION|NOT RUN|busy|refused|Prompt|text|=="
