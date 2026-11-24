#!/usr/bin/env bash
# Kubernetes Launch Kit (l8k) - the network axis: topology discovery and data-plane validation.
# https://github.com/NVIDIA/k8s-launch-kit (Apache-2.0)
TOOL=k8s-launch-kit
. "$(dirname "$0")/_common.sh"
[ -n "${KUBECONFIG:-}" ] || die "set KUBECONFIG: this runner validates the fabric, it does not measure latency"

command -v l8k >/dev/null 2>&1 || die "l8k is not installed (see the upstream README)"
[ -n "${L8K_PROFILE:-}" ] || die "set L8K_PROFILE to the profile to validate (sriov-rdma-shared | host-device | infiniband | spectrum-x); there is no default, because the profile is the claim being tested"

l8k validate --profile "$L8K_PROFILE" --output "$OUT/l8k-report.html" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'k8s-launch-kit exit=%s  report=%s\n' "$code" "$OUT/l8k-report.html"
printf 'k8s-launch-kit: a distributed run over a fabric that failed this report measures the fabric\n'
exit "$code"
