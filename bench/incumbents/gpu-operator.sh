#!/usr/bin/env bash
# # GPU Operator - provenance: driver, toolkit, DCGM and operator versions.
# https://github.com/NVIDIA/gpu-operator (Apache-2.0)
TOOL=gpu-operator
. "$(dirname "$0")/_common.sh"
[ -n "${KUBECONFIG:-}" ] || die "set KUBECONFIG: this runner records cluster state, not latency"
command -v kubectl >/dev/null 2>&1 || die "kubectl is not installed"
kubectl get pods -n gpu-operator -o wide > "$OUT/operator-pods.txt" 2>&1
kubectl get nodes -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.status.nodeInfo.kernelVersion}{"\t"}{.status.nodeInfo.osImage}{"\n"}{end}' > "$OUT/nodes.txt" 2>&1
kubectl get clusterpolicy -o yaml > "$OUT/clusterpolicy.yaml" 2>&1
printf 'gpu-operator: provenance written to %s (pods, nodes, ClusterPolicy)\n' "$OUT"
exit 0
