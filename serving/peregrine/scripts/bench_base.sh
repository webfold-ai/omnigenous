#!/usr/bin/env bash
# The base implementation's request-path latency, on the same machine and the same corpus.
set -u
WORK="${BOXRUN_WORK:-.box}"
cp src/serve/decider.rs "$WORK/head-decider.rs"
cp src/serve/mod.rs "$WORK/head-mod.rs"
cp Cargo.lock "$WORK/head-Cargo.lock"
cp Cargo.toml "$WORK/head-Cargo.toml"
cp examples/serve_latency.rs "$WORK/head-serve_latency.rs"
restore_head() {
  cp "$WORK/head-decider.rs" src/serve/decider.rs
  cp "$WORK/head-mod.rs" src/serve/mod.rs
  cp "$WORK/head-Cargo.lock" Cargo.lock
  cp "$WORK/head-Cargo.toml" Cargo.toml
}
trap restore_head EXIT
BASE_REF="${BASE_REF:-origin/main}"
if test -d .git; then
  git show "$BASE_REF:src/serve/decider.rs" > src/serve/decider.rs
  git show "$BASE_REF:src/serve/mod.rs" > src/serve/mod.rs
  git show "$BASE_REF:Cargo.lock" > Cargo.lock
  git show "$BASE_REF:Cargo.toml" > Cargo.toml
  rm -f src/serve/decider_image_tests.rs
  grep -v 'image: None,' examples/serve_latency.rs > examples/serve_latency.rs.tmp && mv examples/serve_latency.rs.tmp examples/serve_latency.rs
elif test -f .base/decider.rs; then
  cp .base/decider.rs src/serve/decider.rs
  cp .base/mod.rs src/serve/mod.rs
  cp .base/Cargo.lock Cargo.lock
  cp .base/Cargo.toml Cargo.toml
  rm -f src/serve/decider_image_tests.rs
  cp .base/serve_latency.rs examples/serve_latency.rs
  cargo run --release --example serve_latency > "$WORK/base-latency.txt" 2>&1
  echo "base_latency_exit=$?"
fi
restore_head
git checkout -- examples/serve_latency.rs 2>/dev/null || cp "$WORK/head-serve_latency.rs" examples/serve_latency.rs
cargo run --release --example serve_latency > "$WORK/head-latency.txt" 2>&1
echo "head_latency_exit=$?"
