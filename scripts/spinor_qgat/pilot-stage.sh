#!/bin/sh
# Both arms in ONE finite 900s serial stage, at most one CPU / 4GiB group RSS / 1GiB increment.
set -eu
BIN="$CARGO_TARGET_DIR/release/spinor-qgat-experiment"
[ -x "$BIN" ]
mkdir -p "$BOXRUN_WORK/pilot"
sha256sum Cargo.toml Cargo.lock src/*.rs tests/native.rs > "$BOXRUN_WORK/pilot/source.sha256"
sha256sum "$BIN" pubmed.npz > "$BOXRUN_WORK/pilot/input-binary.sha256"
for arm in qgat gatv2; do
    mkdir -p "$BOXRUN_WORK/pilot/$arm"
    /usr/bin/time -v -o "$BOXRUN_WORK/pilot/$arm/process-time.txt" \
        "$BIN" train pubmed.npz "$arm" "$BOXRUN_WORK/pilot/$arm" 100 120 \
        > "$BOXRUN_WORK/pilot/$arm/stdout.json"
    echo "ARM COMPLETED: $arm"
    head -c 16384 "$BOXRUN_WORK/pilot/$arm/receipt.json"
    printf '\n'
done
