#!/bin/bash
# item 708 on the desktop, hold 2: C's 2K seq row, then B2's format and coding 2K rows at chunk 64.
set -u
W=<desktop-home>/item708-rows
. "$W/rows-lib.sh"; export ITEM578_FLOOR_MIB=4000
export SERVEFOLD_MOE_TIER0_BYTES=0 SERVEFOLD_GPU=1 SERVEFOLD_MOE_TIERS=100000000 SERVEFOLD_VRAM_POOL=0 SERVEFOLD_EXPERT_BATCH=0
bench C-2k-seq 2048 128 4096 seq arithmetic --device
export SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=18000000000 SERVEFOLD_VRAM_POOL_REPORT=256 SERVEFOLD_EXPERT_BATCH=1 SERVEFOLD_VRAM_POOL_ROWS=0
bench B2-2k-format 2048 128 4096 64 format --device
bench B2-2k-coding 2048 128 4096 64 coding --device
