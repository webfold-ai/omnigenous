#!/bin/sh
# Both arms in ONE finite 900s serial stage, at most one CPU / 4GiB group RSS / 1GiB increment.
set -eu
BIN="$CARGO_TARGET_DIR/release/spinor-qgat-experiment"
[ -x "$BIN" ]
OUT=${ITEM120_RESULT_DIR:-"$BOXRUN_WORK/pilot"}
case "$OUT" in "$BOXRUN_WORK"/*) ;; *) exit 70;; esac
mkdir -p "$OUT"
sha256sum Cargo.toml Cargo.lock src/*.rs tests/native.rs > "$OUT/source.sha256"
sha256sum "$BIN" pubmed.npz > "$OUT/input-binary.sha256"
for arm in qgat gatv2; do
    mkdir -p "$OUT/$arm"
    /usr/bin/time -v -o "$OUT/$arm/process-time.txt" \
        "$BIN" pilot-train pubmed.npz "$arm" "$OUT/$arm" 100 120 \
        > "$OUT/$arm/stdout.json"
    echo "ARM COMPLETED: $arm"
    head -c 16384 "$OUT/$arm/receipt.json"
    printf '\n'
done
