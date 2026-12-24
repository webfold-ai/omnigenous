#!/bin/bash
# item 708 on the desktop, hold 1: B at 32 (the pool, batch and per-row chain on) and B2 at 32
# (the per-row chain off, the dial of commit efd92b3c) on three arms; B2's 2K row at chunk 64.
set -u
W=<desktop-home>/item708-rows
. "$W/rows-lib.sh"; export ITEM578_FLOOR_MIB=4000
T=SERVEFOLD_MOE_TIERS=100000000; export SERVEFOLD_MOE_TIER0_BYTES=0 SERVEFOLD_GPU=1 SERVEFOLD_VRAM_POOL=1 SERVEFOLD_VRAM_POOL_BYTES=18000000000 SERVEFOLD_VRAM_POOL_REPORT=256 SERVEFOLD_EXPERT_BATCH=1 SERVEFOLD_MOE_TIERS=100000000
bench B-32 32 128 4096 seq,64,auto arithmetic --device --pin "$M/prompts-32.json"
export SERVEFOLD_VRAM_POOL_ROWS=0
bench B2-32 32 128 4096 seq,64,auto arithmetic --device
bench B2-2k-64 2048 128 4096 64 arithmetic --device --pin "$M/prompts-2k.json"
export SERVEFOLD_VRAM_POOL=0 SERVEFOLD_EXPERT_BATCH=0
bench C-32 32 128 4096 seq,auto arithmetic --device
