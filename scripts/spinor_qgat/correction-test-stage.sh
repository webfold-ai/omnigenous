#!/bin/sh
# Run from the independent experiment crate on an approved build host, inside remote-gate.sh.
# Frozen independent fixtures are controls only; this stage performs no PubMed fit/evaluation.
set -eu
cargo fmt --all -- --check
cargo clippy --locked -j1 -p spinor-qgat-experiment --all-targets -- -D warnings
cargo test --locked -j1 -p spinor-qgat-experiment --lib --test native --test correction --test reference -- --nocapture
if [ "${ITEM120_FULL_FD:-0}" = 1 ]; then
  cargo test --locked -j1 -p spinor-qgat-experiment --test reference all_two_layer_parameters_and_inputs_finite_differences -- --ignored --nocapture
fi
