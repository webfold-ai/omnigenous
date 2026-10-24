#!/usr/bin/env bash
# Format, lint and test the three lean crates: cost-estimate, compute-catalog, webtrainer-harness.
# Each is its own standalone workspace (see webtrainer-harness/README.md, "Building"), so this loops rather than using -p.
# The target directory and debug settings keep the disk footprint small; override them in the environment if you like.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_PROFILE_DEV_DEBUG="${CARGO_PROFILE_DEV_DEBUG:-0}" CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
for crate in cost-estimate compute-catalog webtrainer-harness; do
  echo "== $crate"
  (cd "$crate" && cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo test)
done
