#!/usr/bin/env bash
# CloudAI - NVIDIA's benchmark framework: MLPerf-shaped suites across Slurm and Kubernetes.
# https://github.com/NVIDIA/cloudai (Apache-2.0)
TOOL=cloudai
. "$(dirname "$0")/_common.sh"

command -v cloudai >/dev/null 2>&1 || die "cloudai is not installed (pip install 'cloudai[all]')"
[ -n "${CLOUDAI_SYSTEM_CFG:-}" ] || die "set CLOUDAI_SYSTEM_CFG to the system config (Slurm/Kubernetes) CloudAI should drive"

case "$WORKLOAD" in
  throughput|ttft|itl) TEST_SCENARIO="${CLOUDAI_TEST_SCENARIO:-}" ;;
  *)                   die "workload '$WORKLOAD' is not one CloudAI runs here (throughput|ttft|itl)" ;;
esac
[ -n "$TEST_SCENARIO" ] || die "set CLOUDAI_TEST_SCENARIO to the test scenario to run (CloudAI has no default)"

cloudai --system-config "$CLOUDAI_SYSTEM_CFG" --test-scenario "$TEST_SCENARIO" \
  --output-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'cloudai exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
