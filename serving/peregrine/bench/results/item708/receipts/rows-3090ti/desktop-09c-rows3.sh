#!/bin/bash
# item 708 on the desktop, hold 3: B2's 8K row at chunk 64 with its prompt pin file.
set -u
W=<desktop-home>/item708-rows
. "$W/rows-lib.sh"; export ITEM578_FLOOR_MIB=4000
export SERVEFOLD_MOE_TIER0_BYTES=0 SERVEFOLD_GPU=1 SERVEFOLD_MOE_TIERS=100000000 SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=18000000000 SERVEFOLD_VRAM_POOL_REPORT=256 SERVEFOLD_EXPERT_BATCH=1 SERVEFOLD_VRAM_POOL_ROWS=0
bench B2-8k-64 8192 128 12288 64 arithmetic --device --pin "$M/prompts-8k.json"
