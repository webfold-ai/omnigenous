#!/usr/bin/env bash
# Dependency sourcing gate: no local paths, always a resolvable published source.
#
# Rule: every dependency comes from crates.io (semver) or a git source at a pinned rev. A `path`
# dependency resolves only on the machine that has that directory, so the crate graph differs per
# machine and the build is not reproducible. Absolute paths are the worst case: they hard-code one
# laptop's home directory into a manifest everyone else clones.
#
# Sibling `path = "../other-crate"` deps INSIDE the repository are ordinary Rust workspace
# practice and are allowed. What is forbidden is a path that leaves the repository, a path that
# does not exist, and a [patch] that redirects a published crate to a local directory.
#
# Incident that made this a gate: `.cargo/config.toml` patched `guardfold` and `modelfold` to
# `/home/ctown/projects/...`; the workspace then failed to build on the build box at all
# (`failed to read /home/ctown/projects/guardfold/Cargo.toml`).
set -uo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
status=0

report() { echo "DEP-SOURCING VIOLATION: $1"; status=1; }

while IFS= read -r manifest; do
  dir=$(dirname "$manifest")
  # non-comment lines only
  while IFS= read -r line; do
    case "$line" in \#*) continue ;; esac
    p=$(printf '%s' "$line" | sed -n 's/.*path[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p')
    [ -z "$p" ] && continue
    case "$p" in /*) report "absolute path dependency '$p' in $manifest" ; continue ;; esac
    resolved=$(realpath -m "$dir/$p" 2>/dev/null || echo "$dir/$p")
    if [ ! -e "$resolved" ]; then
      report "path dependency '$p' does not exist (resolved $resolved) in $manifest"
    elif [ "${resolved#"$root"/}" = "$resolved" ]; then
      report "path dependency '$p' leaves the repository ($resolved) in $manifest"
    fi
  done < <(grep -E 'path[[:space:]]*=' "$manifest" 2>/dev/null)
done < <(find . -name Cargo.toml -not -path './target/*' -not -path './.git/*' 2>/dev/null)

# [patch] entries that point at a local directory
for cfg in .cargo/config.toml .cargo/config; do
  [ -f "$cfg" ] || continue
  awk '/^\[/{inpatch = ($0 ~ /^\[patch/) ? 1 : 0} inpatch && /path[[:space:]]*=/{print FILENAME": "FNR": "$0}' "$cfg" \
    | while IFS= read -r hit; do report "local-path [patch] at $hit"; done
done

if [ "$status" -ne 0 ]; then
  echo "GATE dep-sourcing exit=1"
  exit 1
fi
echo "GATE dep-sourcing exit=0"
