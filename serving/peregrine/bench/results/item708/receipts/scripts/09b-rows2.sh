#!/bin/bash
# item 708 rows, hold 2: C's 2K seq row, then B's format and coding 2K rows (the 2K x3). Run under
# lease708.sh.
set -u
W=<lane>
. "$W/rows-lib.sh"
export SERVEFOLD_GPU=1 SERVEFOLD_VRAM_POOL=0 SERVEFOLD_EXPERT_BATCH=0
bench C-2k-seq 2048 128 4096 seq arithmetic --device
export SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=5000000000 SERVEFOLD_VRAM_POOL_REPORT=256 SERVEFOLD_EXPERT_BATCH=1
bench B-2k-format 2048 128 4096 seq format --device
bench B-2k-coding 2048 128 4096 seq coding --device
