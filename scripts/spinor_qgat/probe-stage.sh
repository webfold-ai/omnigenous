#!/bin/sh
set -eu
cargo test --locked -j1 -p spinor-qgat-experiment --lib data::tests
cargo test --locked -j1 -p spinor-qgat-experiment --test native pinned_pubmed_native_ingestion -- --ignored --nocapture
cargo build --locked -j1 -p spinor-qgat-experiment --release --bin spinor-qgat-experiment
BIN="$CARGO_TARGET_DIR/release/spinor-qgat-experiment"
mkdir -p "$BOXRUN_WORK/probe"
"$BIN" inspect pubmed.npz > "$BOXRUN_WORK/probe/ingestion.json"
"$BIN" bench pubmed.npz qgat 8 > "$BOXRUN_WORK/probe/qgat-backward.json"
"$BIN" bench pubmed.npz gatv2 8 > "$BOXRUN_WORK/probe/gatv2-backward.json"
printf 'NATIVE PROBE RESULTS\n'
for file in "$BOXRUN_WORK/probe/"*.json; do printf '%s\n' "$file"; head -c 4096 "$file"; printf '\n'; done
sha256sum "$BIN" Cargo.lock
