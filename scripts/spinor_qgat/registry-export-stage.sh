#!/bin/sh
# Metadata-only stage. NO fit/evaluation or shared-registry write. Invoke under the finite gate.
set -eu
cargo test --locked -j1 -p spinor-qgat-experiment --bin registry_export -- --nocapture
cargo build --locked -j1 -p spinor-qgat-experiment --release --bin registry_export
"$CARGO_TARGET_DIR/release/registry_export" "$PWD/registry-input/pubmed" "$PWD/pubmed.npz" "$BOXRUN_WORK/retrospective"
sha256sum src/bin/registry_export.rs "$CARGO_TARGET_DIR/release/registry_export" > "$BOXRUN_WORK/retrospective/exporter.sha256"
