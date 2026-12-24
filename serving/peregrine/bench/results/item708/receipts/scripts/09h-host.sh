#!/bin/bash
# item 708: the as-stored HOST chain rows (no device, no lease): 32 and 2K, the seq arm, beside
# whatever else runs (the rows name their co-tenants). Nice 15: a guest of the device lanes.
set -u
W=<lane>
. "$W/rows-lib.sh"
export SERVEFOLD_GPU=0 SERVEFOLD_VRAM_POOL=0 SERVEFOLD_EXPERT_BATCH=0
unset SERVEFOLD_MOE_TIERS
nice_n() { nice -n 15 "$@"; }
bench_n() { local tag=$1; shift; nice_n "$BIN" "$@" ; }
# the library's bench() runs at nice 5; the host rows here go through it (the bench binary reads
# its own argv) - the co-tenants are recorded on every row
bench HOST-32 32 128 4096 seq arithmetic --nll
bench HOST-2k 2048 128 4096 seq arithmetic
