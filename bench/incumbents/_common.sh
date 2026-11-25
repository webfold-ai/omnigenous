#!/usr/bin/env bash
# Shared preamble for the incumbent runners. Sourced, not executed.
#
# Contract: TARGET and MODEL must be set; WORKLOAD names the scenario. Every script writes the
# tool's raw output under bench/results/incumbents/<tool>/<date>-<rev>/ and prints nothing that the
# tool did not produce.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2

TOOL="${TOOL:?TOOL must be set by the caller}"
TARGET="${TARGET:-}"
MODEL="${MODEL:-}"
WORKLOAD="${WORKLOAD:-ttft}"

die() { printf '%s: %s\n' "$TOOL" "$1" >&2; exit 2; }

[ -n "$TARGET" ] || die "set TARGET to the endpoint under test (e.g. http://127.0.0.1:8080)"
[ -n "$MODEL" ] || die "set MODEL to the model id the endpoint serves"

REV="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
OUT="bench/results/incumbents/$TOOL/$(date -u +%Y-%m-%d)-$REV"
mkdir -p "$OUT"
printf '%s\n' "$0 $*" > "$OUT/command.txt"
printf 'target=%s model=%s workload=%s rev=%s\n' "$TARGET" "$MODEL" "$WORKLOAD" "$REV" >> "$OUT/command.txt"
