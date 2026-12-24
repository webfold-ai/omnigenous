#!/bin/bash
# item 708 rows, hold 1: B (experts on device) at 32 on three arms with the quality column and the
# prompt pin file, B's 2K seq row, then C (experts on host) at 32. Run under lease708.sh.
set -u
W=<lane>
. "$W/rows-lib.sh"
export SERVEFOLD_GPU=1 SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=5000000000 SERVEFOLD_VRAM_POOL_REPORT=256
bench B-32 32 128 4096 seq,64,auto arithmetic --device --nll --pin "$M/prompts-32.json"
bench B-2k-seq 2048 128 4096 seq arithmetic --device --pin "$M/prompts-2k.json"
export SERVEFOLD_VRAM_POOL=0 SERVEFOLD_EXPERT_BATCH=0
bench C-32 32 128 4096 seq,auto arithmetic --device --nll
