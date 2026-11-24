#!/usr/bin/env bash
# # NVSentinel - GPU fault and health events in the measurement window.
# https://github.com/NVIDIA/NVSentinel (Apache-2.0)
TOOL=nvsentinel
. "$(dirname "$0")/_common.sh"
[ -n "${KUBECONFIG:-}" ] || die "set KUBECONFIG: this runner records cluster state, not latency"
command -v kubectl >/dev/null 2>&1 || die "kubectl is not installed"
kubectl get events -A --field-selector reason!=Scheduled > "$OUT/events.txt" 2>&1
kubectl get pods -n nvsentinel -o wide > "$OUT/sentinel-pods.txt" 2>&1
printf 'nvsentinel: events and sentinel state written to %s\n' "$OUT"
printf 'nvsentinel: a run whose window contains XID/health events is not a clean latency sample\n'
exit 0
