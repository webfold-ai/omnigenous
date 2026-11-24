#!/usr/bin/env bash
# Build the arm, find it, and check it against the harness's own arm on the same batch.
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo build -p apeiron-arm --release
ARM=$(find "${CARGO_TARGET_DIR:-$PWD/target}" /home/ctown-admin/factory/.target -name apeiron-arm -type f 2>/dev/null | head -1)
[ -n "$ARM" ] || { echo "no apeiron-arm binary found" >&2; exit 2; }
export APEIRON_ARM="$ARM"
export RIDGE_RATIO="${1:-1e-3}"
echo "APEIRON_ARM=$ARM"
exec python3 mlperf/apeiron_arm/crosscheck.py
