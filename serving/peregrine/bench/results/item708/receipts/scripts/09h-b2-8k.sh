#!/bin/bash
# item 708: the B2 8K row (hold B) - the pool with the batch path and the per-row chain off, the
# chunk-64 arm (the batch path's arm) at 8192 prompt tokens.
set -u
W=<lane>
. "$W/rows-lib.sh"
export SERVEFOLD_GPU=1 SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=5000000000 SERVEFOLD_VRAM_POOL_REPORT=256 SERVEFOLD_VRAM_POOL_ROWS=0 SERVEFOLD_EXPERT_BATCH=1
bench B2-8k-64 8192 128 12288 64 arithmetic --device
