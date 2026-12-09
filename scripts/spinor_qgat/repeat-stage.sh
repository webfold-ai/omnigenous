#!/bin/sh
# Two timing repetitions of the already-fixed single seed, not additional statistical seeds.
set -eu
touch src/lib.rs
cargo build --locked -j1 -p spinor-qgat-experiment --release --bin spinor-qgat-experiment
# A rebuild must reproduce the exact already-tested binary and pinned input before timing.
sha256sum --check "$BOXRUN_WORK/pilot/input-binary.sha256"
for trial in 2 3; do
    export ITEM120_RESULT_DIR="$BOXRUN_WORK/timing-$trial"
    sh item120-pilot.sh
    for arm in qgat gatv2; do
        expected=$(jq -er .final_parameter_sha256 "$BOXRUN_WORK/pilot/$arm/receipt.json")
        actual=$(jq -er .final_parameter_sha256 "$ITEM120_RESULT_DIR/$arm/receipt.json")
        [ "$actual" = "$expected" ] || { echo "parameter replay mismatch: $trial $arm"; exit 1; }
        echo "deterministic parameter replay: trial=$trial arm=$arm sha256=$actual"
    done
done
