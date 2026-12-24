#!/bin/bash
# item 708: the B2 rows - the pool with the batch path and the per-ROW chain OFF
# (SERVEFOLD_VRAM_POOL_ROWS=0, the dial of commit efd92b3c): B2 at 32 on three arms, the 2K seq
# row, and the 8K row at chunk 64 (the batch path's arm; the first 8K row was the seq arm's).
# Needs the bench built at efd92b3c or later. One lease hold.
set -u
W=<lane>
. "$W/rows-lib.sh"
export SERVEFOLD_GPU=1 SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=5000000000 SERVEFOLD_VRAM_POOL_REPORT=256 SERVEFOLD_VRAM_POOL_ROWS=0 SERVEFOLD_EXPERT_BATCH=1
bench B2-32 32 128 4096 seq,64,auto arithmetic --device
bench B2-2k-seq 2048 128 4096 seq arithmetic --device
bench B2-2k-64 2048 128 4096 64 arithmetic --device
