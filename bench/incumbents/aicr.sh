#!/usr/bin/env bash
# # AICR - the recipe / validation report for the target cluster.
# https://github.com/NVIDIA/aicr (Apache-2.0)
TOOL=aicr
. "$(dirname "$0")/_common.sh"
[ -n "${KUBECONFIG:-}" ] || die "set KUBECONFIG: this runner records cluster state, not latency"
command -v aicr >/dev/null 2>&1 || die "aicr is not installed (see the upstream README)"
aicr validate --output "$OUT/aicr-report.yaml" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'aicr exit=%s  report=%s\n' "$code" "$OUT/aicr-report.yaml"
exit "$code"
