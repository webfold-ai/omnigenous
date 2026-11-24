#!/usr/bin/env bash
# # Knavigator - a scheduling scenario (chaos / comparison) on the cluster.
# https://github.com/NVIDIA/knavigator (Apache-2.0)
TOOL=knavigator
. "$(dirname "$0")/_common.sh"
[ -n "${KUBECONFIG:-}" ] || die "set KUBECONFIG: this runner records cluster state, not latency"
command -v knavigator >/dev/null 2>&1 || die "knavigator is not installed (see the upstream README)"
[ -n "${KNAV_SCENARIO:-}" ] || die "set KNAV_SCENARIO to the scenario to run (Knavigator has no default)"
knavigator run -c "$KNAV_SCENARIO" --output-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'knavigator exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
