#!/usr/bin/env bash
set -u
WORK="${BOXRUN_WORK:-.box}"
cargo test --lib --locked > "$WORK/head-test.log" 2>&1; echo "test_exit=$?"
cargo run --release --example serve_latency > "$WORK/head-latency.txt" 2>&1; echo "bench_exit=$?"
cargo clippy --lib --locked --no-deps -- -D warnings > "$WORK/head-clippy.log" 2>&1; echo "clippy_exit=$?"
cargo fmt --all -- --check > "$WORK/head-fmt.log" 2>&1; echo "fmt_exit=$?"
