#!/bin/bash
# item 708 rows, hold 3: B's 8K row (the 8K x1) with its prompt pin file. Run under lease708.sh.
set -u
W=<lane>
. "$W/rows-lib.sh"
export SERVEFOLD_GPU=1 SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=5000000000 SERVEFOLD_VRAM_POOL_REPORT=256 SERVEFOLD_EXPERT_BATCH=1
bench B-8k-seq 8192 128 12288 seq arithmetic --device --pin "$M/prompts-8k.json"
