#!/usr/bin/env bash
# Core pin freshness: a pin is CHECKED against the remote's main, never assumed.
#
# Why this exists: every crate here pinned `apeiron` at a rev 40 commits behind its remote's main,
# and that remote is one of TWO diverged lineages - so work was rebuilt that already existed, and the
# engine optimisation work that only the other lineage has was invisible. See
# `docs/APEIRON-UPSTREAM-DELTA.md`.
#
# Fails when a pin is not an ancestor of the remote's main (a pin on a divergent fork) or when it is
# more than MAX_BEHIND commits behind. Reports the distance even when it passes.
set -uo pipefail
cd "$(dirname "$0")/.."
MAX_BEHIND=${MAX_BEHIND:-50}
status=0

pins=$(grep -rhoE 'git = "https://github\.com/[^"]+", rev = "[0-9a-f]{7,40}"' --include='Cargo.toml' . 2>/dev/null | sort -u)
[ -z "$pins" ] && { echo "GATE core-pins exit=0 (no git pins found)"; exit 0; }

while IFS= read -r line; do
  [ -z "$line" ] && continue
  url=$(printf '%s' "$line" | sed -E 's/.*git = "([^"]+)".*/\1/')
  rev=$(printf '%s' "$line" | sed -E 's/.*rev = "([0-9a-f]+)".*/\1/')
  main=$(timeout 60 git ls-remote "$url" refs/heads/main 2>/dev/null | awk '{print $1}')
  if [ -z "$main" ]; then
    echo "UNREACHABLE $url ($rev)"
    continue
  fi
  if [ "$main" = "$rev" ]; then
    echo "PIN $url $rev == main"
    continue
  fi
  repo=$(basename "$url" .git)
  clone=$(find "${CARGO_HOME:-$HOME/.cargo}/git/db" -maxdepth 1 -name "${repo}-*" 2>/dev/null | head -1)
  if [ -n "$clone" ] && git -C "$clone" cat-file -e "${rev}^{commit}" 2>/dev/null; then
    if git -C "$clone" merge-base --is-ancestor "$rev" "$main" 2>/dev/null; then
      n=$(git -C "$clone" rev-list --count "$rev".."$main" 2>/dev/null || echo 0)
      echo "PIN $url $rev -> main ${main:0:7} : $n behind"
      if [ "$n" -gt "$MAX_BEHIND" ]; then
        echo "STALE $url is $n commits behind main"
        status=1
      fi
    else
      echo "DIVERGED $url $rev is NOT an ancestor of main ${main:0:7} - the pin is on a fork"
      status=1
    fi
  else
    echo "PIN $url $rev -> main ${main:0:7} (distance unknown: no local clone for $repo)"
  fi
done <<<"$pins"

if [ "$status" -ne 0 ]; then
  echo "GATE core-pins exit=1"
  exit 1
fi
echo "GATE core-pins exit=0"
