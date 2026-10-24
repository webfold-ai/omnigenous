#!/usr/bin/env bash
# Regenerate nix/harness/Cargo.lock for the tree the flake builds (the three crates plus the flake's .cargo/config.toml
# [patch] for hashtrinity). Needs network (crates.io and the ai-gateway git dependency) and a cargo on PATH.
#   nix/harness/gen-lock.sh            sync the lock with the manifests, keeping locked versions
#   nix/harness/gen-lock.sh --check    fail if the lock does not match the manifests
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export CARGO_NET_GIT_FETCH_WITH_CLI=true
tmp="$(mktemp -d)"; trap 'chmod -R u+w "$tmp"; rm -rf "$tmp"' EXIT
cp -r "$(nix build "$here#webtrain-harness-tree" --no-link --print-out-paths)/." "$tmp/"
chmod -R u+w "$tmp"
[ -f "$here/Cargo.lock" ] && cp "$here/Cargo.lock" "$tmp/Cargo.lock"

# quorum (std only): its own lock
qt="$(mktemp -d)"; cp -r "$here/../../quorum/." "$qt/"; rm -rf "$qt/target"; [ -f "$here/quorum.Cargo.lock" ] && cp "$here/quorum.Cargo.lock" "$qt/Cargo.lock"; (cd "$qt" && cargo metadata --format-version 1 >/dev/null); cp "$qt/Cargo.lock" "$here/quorum.Cargo.lock"; rm -rf "$qt"
case "${1:-}" in
  --check) (cd "$tmp" && cargo metadata --locked --format-version 1 >/dev/null) && echo "nix/harness/Cargo.lock is current" ;;
  *)       (cd "$tmp" && cargo metadata --format-version 1 >/dev/null); cp "$tmp/Cargo.lock" "$here/Cargo.lock"; echo "synced nix/harness/Cargo.lock" ;;
esac
