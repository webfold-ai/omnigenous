#!/usr/bin/env bash
# inference-perf - the cluster-shaped load generator (Kubernetes SIGs).
# https://github.com/kubernetes-sigs/inference-perf (Apache-2.0)
TOOL=inference-perf
. "$(dirname "$0")/_common.sh"

command -v inference-perf >/dev/null 2>&1 || die "inference-perf is not installed (pip install inference-perf)"

inference-perf --config <(printf 'api:\n  type: completion\n  streaming: true\nload:\n  type: constant\n  stages:\n  - rate: 4\n    duration: 60\nserver:\n  type: vllm\n  model_name: %s\n  base_url: %s\nreport:\n  request_lifecycle:\n    summary: true\n' "$MODEL" "$TARGET") \
  --output-dir "$OUT" 2>&1 | tee "$OUT/stdout.log"
code=${PIPESTATUS[0]}
printf 'inference-perf exit=%s  raw=%s\n' "$code" "$OUT"
exit "$code"
