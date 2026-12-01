#!/bin/sh
set -eu
[ -f Cargo.lock ] || cargo generate-lockfile
cargo test --locked -j1 -p spinor-qgat-experiment --lib --test native -- --nocapture
